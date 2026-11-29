import asyncio
import base64
import json
import struct
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import main
from app.endpoint_settings import DEFAULTS
from app.google_audio import TranslationCoordinator, TranslationFailure
from app.openai_audio import OpenAIAudioSession, PCM24k
from app.openai_translation import (
    OpenAIPairTranslator,
    OpenAIUnavailable,
    ResponsesHTTP,
    ResponsesSocket,
    response_body,
    validated_response,
)


def response(en="Yes", ru="Да"):
    return {
        "id": "resp_1",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": json.dumps({"en": en, "ru": ru})}
                ],
            }
        ],
    }


class Socket:
    def __init__(self):
        self.sent = []
        self.inbound = asyncio.Queue()

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    async def recv(self):
        return json.dumps(await self.inbound.get())

    async def close(self):
        await self.inbound.put(None)

    async def __aiter__(self):
        while (event := await self.inbound.get()) is not None:
            yield json.dumps(event)


def test_streamed_http_validates_the_completed_pair_and_one_final_retry():
    async def scenario():
        calls = []

        async def handle(request):
            calls.append(json.loads(await request.aread()))
            if len(calls) == 1:
                return httpx.Response(429)
            event = {"type": "response.completed", "response": response()}
            return httpx.Response(
                200,
                text="event: response.completed\ndata: " + json.dumps(event) + "\n\n",
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            translator = OpenAIPairTranslator(ResponsesHTTP(client), DEFAULTS)
            assert await translator.translate("Ano.", "final") == {
                "en": "Yes",
                "ru": "Да",
            }
        assert len(calls) == 2
        body = calls[-1]
        assert (
            body["stream"]
            and body["model"] == "gpt-6-luna"
            and body["service_tier"] == "fast"
        )
        assert (
            body["reasoning"] == {"effort": "none"} and body["text"]["format"]["strict"]
        )
        assert "stream_id" not in body and not body["store"]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "invalid",
    [
        {"status": "incomplete", "output": []},
        {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "refusal"}]}],
        },
        {
            "status": "completed",
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "[]"}]}
            ],
        },
        response(ru=" "),
    ],
)
def test_invalid_or_partial_output_is_never_shown(invalid):
    with pytest.raises(TranslationFailure):
        validated_response(invalid)


def test_websocket_warmup_demultiplexes_concurrent_lanes_and_disconnects():
    async def scenario():
        ws = Socket()
        transport = ResponsesSocket(ws)
        reader = asyncio.create_task(transport.receive())
        warm = asyncio.create_task(transport.warmup())
        await asyncio.sleep(0)
        assert ws.sent[0]["generate"] is False
        await ws.inbound.put(
            {
                "type": "response.completed",
                "stream_id": "warmup",
                "response": {"id": "seed"},
            }
        )
        await warm
        preview = asyncio.create_task(
            transport.create(response_body("před"), "interim")
        )
        final = asyncio.create_task(transport.create(response_body("po"), "final"))
        await asyncio.sleep(0)
        old, new = ws.sent[-2:]
        assert old["stream_id"] != new["stream_id"]
        assert old["previous_response_id"] == new["previous_response_id"] == "seed"
        assert "stream" not in new
        await ws.inbound.put(
            {
                "type": "response.completed",
                "stream_id": new["stream_id"],
                "response": response(),
            }
        )
        assert validated_response(await final)["en"] == "Yes"
        assert not preview.done()
        await ws.close()
        await reader
        with pytest.raises(OpenAIUnavailable):
            await preview

    asyncio.run(scenario())


def test_socket_reuses_lanes_after_their_reply_and_ignores_cancelled_preview():
    async def scenario():
        socket = Socket()
        transport = ResponsesSocket(socket)
        reader = asyncio.create_task(transport.receive())

        async def begin(text):
            pending = asyncio.create_task(
                transport.create(response_body(text), "interim")
            )
            await asyncio.sleep(0)
            return pending, socket.sent[-1]["stream_id"]

        async def reply(lane, data):
            await socket.inbound.put(
                {"type": "response.completed", "stream_id": lane, "response": data}
            )

        old, old_lane = await begin("dříve")
        old.cancel()
        with pytest.raises(asyncio.CancelledError):
            await old
        current, lane = await begin("nyní")
        assert lane != old_lane
        await reply(old_lane, {"id": "stale"})
        await reply(lane, {"id": "current"})
        assert (await current)["id"] == "current"
        for index in range(
            40
        ):  # A session commonly exceeds the provider's 32 lifetime lane names.
            current, lane = await begin("další")
            await reply(lane, {"id": str(index)})
            assert (await current)["id"] == str(index)
        assert len({event["stream_id"] for event in socket.sent}) == 2
        current, lane = await begin("nedokončené")
        await socket.inbound.put({"type": "response.completed", "stream_id": lane})
        with pytest.raises(OpenAIUnavailable):
            await asyncio.wait_for(current, 1)
        await socket.close()
        await reader

    asyncio.run(scenario())


@pytest.mark.parametrize("already_done", [True, False])
def test_identical_preview_reused_only_for_matching_final_in_same_segment(already_done):
    async def scenario():
        calls, displayed = [], []
        entered, release, previewed = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class Translator:
            interim_matches_final = True

            async def translate(self, text, kind):
                calls.append((text, kind))
                entered.set()
                await release.wait()
                return {"en": "Yes", "ru": "Да"}

        async def emit(value):
            displayed.append(value["type"])
            previewed.set()

        actor = TranslationCoordinator(Translator(), emit)
        task = asyncio.create_task(actor.run())
        actor.submit("interim", "Ano")
        await entered.wait()
        if already_done:
            release.set()
            await previewed.wait()
        actor.submit("final", "Ano")
        actor.submit("final", "Ano")
        actor.close()
        release.set()
        await asyncio.wait_for(task, 1)
        assert calls == [("Ano", "interim"), ("Ano", "final")]
        assert displayed == (["interim"] if already_done else []) + ["final", "final"]

    asyncio.run(scenario())


def test_resampling_is_continuous_across_short_and_odd_sized_frames():
    samples = struct.pack("<101h", *range(-50, 51))
    together = PCM24k().convert(samples)
    converter = PCM24k()
    split = b"".join(
        converter.convert(samples[i : i + 14]) for i in range(0, len(samples), 14)
    )
    assert split == together and len(split) == 304
    first, *rest = struct.unpack("<152h", split)
    assert first == -50 and max(rest) <= 50 and min(rest) >= -50


def test_realtime_orders_corrected_finals_by_committed_item_and_drains_stop():
    async def scenario():
        ws = Socket()
        session = OpenAIAudioSession(ws, DEFAULTS)
        await ws.inbound.put({"type": "session.updated"})
        await session.configure()
        config = ws.sent[0]["session"]["audio"]["input"]
        assert config["turn_detection"] is None
        assert config["format"] == {"type": "audio/pcm", "rate": 24000}
        assert config["transcription"] == {
            "model": "gpt-live-transcribe",
            "languages": ["cs"],
            "delay": "low",
        }
        await session.send_audio(bytes(3200))
        await session.commit()
        await session.send_audio(bytes(80))
        await session.end_input()
        assert sum(e["type"] == "input_audio_buffer.commit" for e in ws.sent) == 2
        pcm = [
            base64.b64decode(e["audio"])
            for e in ws.sent
            if e["type"] == "input_audio_buffer.append"
        ]
        assert sum(map(len, pcm)) == 2 * 4800
        prefix = "conversation.item.input_audio_transcription."
        for event in [
            {"type": prefix + "delta", "item_id": "a", "delta": "ne"},
            {"type": prefix + "delta", "item_id": "a", "delta": "ní"},
            {
                "type": "input_audio_buffer.committed",
                "item_id": "a",
                "previous_item_id": None,
            },
            {
                "type": "input_audio_buffer.committed",
                "item_id": "b",
                "previous_item_id": "a",
            },
            {"type": prefix + "completed", "item_id": "b", "transcript": "Druhá."},
            {"type": prefix + "completed", "item_id": "b", "transcript": "Druhá."},
            {"type": prefix + "completed", "item_id": "a", "transcript": "Je první."},
        ]:
            await ws.inbound.put(event)
        events = [e async for e in session.transcripts()]
        assert events == [
            ("interim", "ne"),
            ("interim", "není"),
            ("final", "Je první."),
            ("final", "Druhá."),
        ]

    asyncio.run(scenario())


def test_realtime_empty_final_withdraws_its_preview_and_stop_needs_no_socket_close():
    async def scenario():
        ws = Socket()
        session = OpenAIAudioSession(ws, DEFAULTS)
        await session.send_audio(bytes(3200))
        await session.commit()
        stream = session.transcripts()
        prefix = "conversation.item.input_audio_transcription."
        for event in [
            {
                "type": "input_audio_buffer.committed",
                "item_id": "a",
                "previous_item_id": None,
            },
            {"type": prefix + "delta", "item_id": "a", "delta": "náhled"},
            {"type": prefix + "completed", "item_id": "a", "transcript": ""},
        ]:
            await ws.inbound.put(event)
        assert await anext(stream) == ("interim", "náhled")
        assert await anext(stream) == ("interim", "")
        waiting = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        await session.end_input()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(waiting, 1)
        assert ws.inbound.empty()

    asyncio.run(scenario())


def test_realtime_disconnect_after_stop_with_unconfirmed_commit_is_visible():
    async def scenario():
        ws = Socket()
        session = OpenAIAudioSession(ws, DEFAULTS)
        await session.send_audio(bytes(32))
        await session.end_input()
        await ws.close()
        with pytest.raises(OpenAIUnavailable):
            await anext(session.transcripts())
        assert session.submitted == 1 and session.finished == 0

    asyncio.run(scenario())


def test_completed_item_reports_only_numeric_transcription_usage_once(monkeypatch):
    session = OpenAIAudioSession(Socket(), DEFAULTS)
    events = []
    monkeypatch.setattr(
        main.diagnostics, "event", lambda name, **fields: events.append((name, fields))
    )
    completed = {
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": "id",
        "transcript": "obsah",
        "usage": {"type": "duration", "seconds": 1.5, "other": "obsah"},
    }
    assert list(session.events(completed)) == []
    assert list(session.events(completed)) == []
    assert events == [("transcription_usage", {"audio_ms": 1500})]


def test_openai_only_deployment_uses_both_routes_and_keeps_keys_private(monkeypatch):
    monkeypatch.setattr(main, "CAPTION_PROVIDER", "openai")
    monkeypatch.setattr(main, "GEMINI_API_KEY", "")
    monkeypatch.setattr(main, "OPENAI_API_KEY", "")
    monkeypatch.setattr(main, "AUTH_ENABLED", False)
    client = TestClient(main.app)
    assert client.get("/health/ready").status_code == 503
    monkeypatch.setattr(main, "OPENAI_API_KEY", "server-only-fixture")
    assert client.get("/health/ready").status_code == 200
    page = client.get("/").text
    assert 'data-audio-provider="OpenAI"' in page and "server-only-fixture" not in page

    class Translator:
        async def translate(self, text, kind):
            return {"en": "Short.", "ru": "Коротко."}

    @asynccontextmanager
    async def translator(key, mode, settings):
        yield Translator()

    @asynccontextmanager
    async def audio(key, settings):
        class Speech:
            def __init__(self):
                self.stop = asyncio.Event()

            async def send_audio(self, pcm):
                pass

            async def end_input(self):
                self.stop.set()

            async def transcripts(self):
                await self.stop.wait()
                yield "final", "Krátce."

            async def close(self):
                pass

        yield Speech()

    monkeypatch.setattr(main, "openai_translator", translator)
    monkeypatch.setattr(main, "openai_audio_session", audio)
    for path in ("transcript", "audio"):
        with client.websocket_connect(
            "/ws/" + path, headers={"origin": "http://testserver"}
        ) as ws:
            assert ws.receive_json()["type"] == "ready"
            if path == "transcript":
                ws.send_json({"type": "final", "text": "Krátce."})
            else:
                ws.send_bytes(bytes(3200))
            ws.send_json({"type": "stop"})
            values = []
            with pytest.raises(WebSocketDisconnect) as stopped:
                while True:
                    m = ws.receive_json()
                    if m["type"] != "telemetry":
                        values.append(m)
            assert stopped.value.code == 1000
            assert values == [
                {"type": "final", "en": "Short.", "ru": "Коротко."},
                {"type": "ended"},
            ]
