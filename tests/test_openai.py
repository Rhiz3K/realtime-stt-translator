import asyncio
import base64
import json
import logging
import struct
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import diagnostics, google_audio, main, openai_audio, openai_translation
from app.endpoint_settings import DEFAULTS, EndpointSettings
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
            if isinstance(event, Exception):
                raise event
            yield json.dumps(event)


def diagnostic_records(caplog):
    return [
        json.loads(record.getMessage().removeprefix("translator "))
        for record in caplog.records
        if record.getMessage().startswith("translator ")
    ]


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


def test_sequential_streamed_http_captions_reuse_the_same_connection(monkeypatch):
    async def scenario():
        requests = []
        serving = set()
        event = {"type": "response.completed", "response": response()}
        result = ("data: " + json.dumps(event) + "\n\n").encode()

        async def serve(reader, writer):
            serving.add(asyncio.current_task())
            try:
                while True:
                    headers = await reader.readuntil(b"\r\n\r\n")
                    size = next(
                        int(line.split(b":", 1)[1])
                        for line in headers.splitlines()
                        if line.lower().startswith(b"content-length:")
                    )
                    await reader.readexactly(size)
                    requests.append(writer.get_extra_info("peername"))
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                    )
                    writer.write(f"{len(result):x}\r\n".encode() + result + b"\r\n")
                    await writer.drain()
                    await asyncio.sleep(0.01)
                    writer.write(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
                    await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionError):
                pass
            finally:
                writer.close()
                serving.discard(asyncio.current_task())

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setattr(
                openai_translation, "RESPONSES_URL", f"http://127.0.0.1:{port}/"
            )
            async with httpx.AsyncClient(trust_env=False) as client:
                translator = OpenAIPairTranslator(ResponsesHTTP(client), DEFAULTS)
                for text in ("Jedna.", "Dvě.", "Tři."):
                    assert await translator.translate(text, "final") == {
                        "en": "Yes",
                        "ru": "Да",
                    }
            await asyncio.gather(*serving)
        assert len(requests) == 3 and len(set(requests)) == 1

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("trailer", ["stalled", "disconnected"])
def test_completed_http_translation_survives_a_missing_chunk_terminator(trailer):
    async def scenario():
        calls = []
        release = asyncio.Event()
        closed = asyncio.Event()

        class StalledBody(httpx.AsyncByteStream):
            async def __aiter__(self):
                event = {"type": "response.completed", "response": response()}
                yield ("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n").encode()
                if trailer == "stalled":
                    await release.wait()
                raise httpx.RemoteProtocolError("incomplete chunked read")

            async def aclose(self):
                closed.set()

        def handle(request):
            calls.append(request)
            return httpx.Response(200, stream=StalledBody())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            transport = ResponsesHTTP(client)
            translator = OpenAIPairTranslator(transport, DEFAULTS)
            try:
                pair = await asyncio.wait_for(translator.translate("Ano.", "final"), 1)
                assert pair == {"en": "Yes", "ru": "Да"}
                assert len(calls) == 1
            finally:
                release.set()
                await transport.close()
            assert closed.is_set()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "data, code",
    [
        ("{invalid", "invalid_json"),
        ("[]", "invalid_response"),
        ('{"type":"response.completed"}', "invalid_response"),
        ('{"type":"response.completed","response":[]}', "invalid_response"),
    ],
)
def test_malformed_response_stream_reports_one_timed_failure(
    data, code, monkeypatch, caplog
):
    now = 1.0
    calls = 0
    monkeypatch.setattr(
        openai_translation, "time", SimpleNamespace(monotonic=lambda: now)
    )
    caplog.set_level(logging.INFO, logger="uvicorn.error")

    async def handle(_request):
        nonlocal calls, now
        calls += 1
        now += 0.237
        return httpx.Response(200, text=f"data: {data}\n\n")

    async def scenario():
        with diagnostics.session("web_speech"):
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handle)
            ) as client:
                translator = OpenAIPairTranslator(ResponsesHTTP(client), DEFAULTS)
                with pytest.raises(TranslationFailure) as failed:
                    await translator.translate("Ano.", "final")
                assert failed.value.diagnostic_code == code

    asyncio.run(scenario())
    assert calls == 1
    records = diagnostic_records(caplog)
    attempts = [r for r in records if r["event"] == "translation_attempt_failed"]
    assert [(r["attempt"], r["attempt_ms"], r["error_code"]) for r in attempts] == [
        (1, 237, code)
    ]
    assert records[-1]["retries"] == 0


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
        {"status": "completed", "output": [None]},
        {"status": "completed", "output": [{"type": "message", "content": None}]},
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


def test_socket_write_disconnect_releases_the_other_pending_lane(monkeypatch):
    async def scenario():
        socket = Socket()
        transport = ResponsesSocket(socket)
        reader = asyncio.create_task(transport.receive())
        preview = asyncio.create_task(
            transport.create(response_body("náhled"), "interim")
        )
        await asyncio.sleep(0)

        async def broken_write(_raw):
            raise ConnectionResetError()

        monkeypatch.setattr(socket, "send", broken_write)
        with pytest.raises(OpenAIUnavailable):
            await transport.create(response_body("hotovo"), "final")
        assert isinstance(transport.disconnected.result(), OpenAIUnavailable)
        with pytest.raises(OpenAIUnavailable):
            await asyncio.wait_for(preview, 1)
        await socket.close()
        await reader

    asyncio.run(scenario())


@pytest.mark.parametrize("already_done", [True, False], ids=["cached", "in-flight"])
def test_identical_preview_reused_only_for_matching_final_in_same_segment(
    already_done, monkeypatch, caplog
):
    now = 1.0
    monkeypatch.setattr(google_audio, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(google_audio, "INTERIM_DEBOUNCE_SECONDS", 0)
    caplog.set_level(logging.INFO, logger="uvicorn.error")

    async def scenario():
        calls, displayed, reports = [], [], []
        entered, release, previewed = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class Transport:
            async def create(self, body, kind):
                nonlocal now
                calls.append((body["input"], kind))
                if kind == "interim":
                    entered.set()
                    await release.wait()
                    now += 0.375
                else:
                    now += 0.125
                return response()

        async def emit(value):
            nonlocal now
            now += 1.0  # Time spent sending to the browser.
            displayed.append(value["type"])
            previewed.set()

        async def report(value):
            nonlocal now
            now += 0.5
            reports.append(value)

        with diagnostics.session("web_speech"):
            actor = TranslationCoordinator(
                OpenAIPairTranslator(Transport(), DEFAULTS), emit, report
            )
            task = asyncio.create_task(actor.run())
            actor.submit("interim", "Ano")
            await asyncio.wait_for(entered.wait(), 1)
            if already_done:
                release.set()
                await asyncio.wait_for(previewed.wait(), 1)
            actor.submit("final", "Ano")
            actor.submit("final", "Ano")
            actor.close()
            release.set()
            await asyncio.wait_for(task, 1)
        assert calls == [("Ano", "interim"), ("Ano", "final")]
        assert displayed == (["interim"] if already_done else []) + ["final", "final"]
        timings = [
            (r["kind"], r["translation_ms"])
            for r in reports
            if r["stage"] == "translated"
        ]
        assert timings == ([("interim", 375)] if already_done else []) + [
            ("final", 375),
            ("final", 125),
        ]

    asyncio.run(scenario())
    records = diagnostic_records(caplog)
    for event in ("translation_started", "translation_succeeded"):
        assert [(r["kind"], r["work_id"]) for r in records if r["event"] == event] == [
            ("interim", 1),
            ("final", 3),
        ]
    assert [
        r["translation_ms"] for r in records if r["event"] == "translation_succeeded"
    ] == [
        375,
        125,
    ]
    assert [r["work_id"] for r in records if r["event"] == "translation_reused"] == [2]
    summary = records[-1]
    assert summary["interim_started"] == summary["interim_succeeded"] == 1
    assert summary["final_started"] == summary["final_succeeded"] == 1
    assert summary["final_received"] == 2 and summary["final_reused"] == 1


def test_socket_loss_preserves_cached_pair_and_counts_only_unreported_finals():
    async def scenario():
        disconnected = asyncio.get_running_loop().create_future()
        previewed, failed = asyncio.Event(), asyncio.Event()
        calls, messages = [], []

        async def translate(text, kind):
            calls.append((text, kind))
            if kind == "final":
                raise TranslationFailure("failed request")
            return {"en": "Again.", "ru": "Снова."}

        async def emit(message):
            messages.append(message)
            if message["type"] == "interim":
                previewed.set()
            elif message["type"] == "error":
                failed.set()

        translator = SimpleNamespace(
            interim_matches_final=True, disconnected=disconnected, translate=translate
        )
        actor = TranslationCoordinator(translator, emit)
        worker = asyncio.create_task(actor.run())
        actor.submit("final", "První.")
        await failed.wait()
        actor.submit("interim", "Znovu.")
        await previewed.wait()
        disconnected.set_result(OpenAIUnavailable())
        actor.submit("final", "Znovu.")
        actor.submit("final", "Znovu.")
        actor.close()
        await worker
        await actor.report_missing_finals()

        gap = {"type": "error", "code": "translation_failed", "recoverable": True}
        pair = {"en": "Again.", "ru": "Снова."}
        assert messages == [gap, {"type": "interim", **pair}, {"type": "final", **pair}, gap]
        assert calls == [("První.", "final"), ("Znovu.", "interim")]

    asyncio.run(asyncio.wait_for(scenario(), 2))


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


@pytest.mark.parametrize("predecessor", [{}, {"previous_item_id": None}])
def test_unlinked_commits_extend_the_known_chain_across_out_of_order_events(
    predecessor,
):
    session = OpenAIAudioSession(Socket(), DEFAULTS)
    session.submitted = 4
    events = []
    for item, fields in [
        ("c", {"previous_item_id": "b"}),
        ("a", predecessor),
        ("b", predecessor),
        ("d", predecessor),
    ]:
        events.extend(
            session.events(
                {"type": "input_audio_buffer.committed", "item_id": item, **fields}
            )
        )
    for item in ("d", "c", "b", "a"):
        events.extend(session.events(transcription(item, "completed", transcript=item)))
    assert events == [("final", item) for item in "abcd"]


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


class EndpointSocket(Socket):
    """Acknowledge setup and let each endpoint test drive the provider messages."""

    def __init__(self):
        super().__init__()
        self.requests = asyncio.Queue()

    async def send(self, raw):
        await super().send(raw)
        event = self.sent[-1]
        if event["type"] == "session.update":
            await self.inbound.put({"type": "session.updated"})
        elif event.get("generate") is False:
            await self.inbound.put(
                {
                    "type": "response.completed",
                    "stream_id": event["stream_id"],
                    "response": {"id": "seed"},
                }
            )
        else:
            await self.requests.put(event)

    async def next_request(self, kind):
        async with asyncio.timeout(1):
            while True:
                event = await self.requests.get()
                if event["type"] == kind:
                    return event


@pytest.fixture
def openai_endpoints(monkeypatch, settings_store):
    speech, responses = EndpointSocket(), EndpointSocket()
    settings = EndpointSettings(
        segment_min_seconds=0.1, segment_target_seconds=0.1, segment_max_seconds=0.1
    )
    monkeypatch.setattr(settings_store, "load", lambda: (settings, 0))
    monkeypatch.setattr(main, "CAPTION_PROVIDER", "openai")
    monkeypatch.setattr(main, "OPENAI_TRANSLATION_TRANSPORT", "websocket")
    monkeypatch.setattr(main, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(main, "AUTH_ENABLED", False)

    @asynccontextmanager
    async def connect(url, _key):
        yield {
            "wss://api.openai.com/v1/responses": responses,
            "wss://api.openai.com/v1/realtime?intent=transcription": speech,
        }[url]

    monkeypatch.setattr(openai_translation, "openai_socket", connect)
    monkeypatch.setattr(openai_audio, "openai_socket", connect)
    return TestClient(main.app), speech, responses


def next_message(ws):
    while (message := ws.receive_json())["type"] == "telemetry":
        pass
    return message


@pytest.mark.parametrize("path", ["transcript", "audio"])
def test_disconnect_during_provider_setup_cancels_setup_and_releases_slot(
    openai_endpoints, monkeypatch, caplog, path
):
    client, speech, responses = openai_endpoints
    setup_started, setup_cancelled, released = (threading.Event() for _ in range(3))
    starting_socket = speech if path == "audio" else responses
    original_send = starting_socket.send
    close_code = 1001

    class Slot(threading.BoundedSemaphore):
        def release(self):
            super().release()
            released.set()

    async def hold_first_setup(raw):
        if not setup_started.is_set():
            setup_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                setup_cancelled.set()
                raise
        await original_send(raw)

    monkeypatch.setattr(starting_socket, "send", hold_first_setup)
    monkeypatch.setattr(main, "_audio_session_slots", Slot(1))
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    headers = {"origin": "http://testserver"}
    with client, client.websocket_connect(f"/ws/{path}", headers=headers) as ws:
        assert setup_started.wait(2)
        ws.close(code=close_code)
        assert released.wait(2)
        assert setup_cancelled.is_set()

        # A new session can use the only paid slot immediately.
        with client.websocket_connect(f"/ws/{path}", headers=headers) as next_ws:
            assert next_message(next_ws) == {"type": "ready"}
            next_ws.send_json({"type": "stop"})
            assert next_message(next_ws) == {"type": "ended"}

    records = diagnostic_records(caplog)
    first_session = [
        record for record in records if record["session_id"] == records[0]["session_id"]
    ]
    assert first_session[-1]["outcome"] == "client_disconnect"
    assert [
        record["close_code"]
        for record in first_session
        if record["event"] == "session_disconnect"
    ] == [close_code]
    assert not any(
        record["event"] in {"session_ready", "session_error"} for record in first_session
    )


@pytest.mark.parametrize("path", ["transcript", "audio"])
def test_startup_reader_passes_buffered_stop_to_session(openai_endpoints, monkeypatch, path):
    client, _, responses = openai_endpoints
    held = asyncio.Event()
    started = threading.Event()
    original_send = responses.send

    async def hold_warmup(raw):
        if json.loads(raw).get("generate") is False:
            started.set()
            await held.wait()
        await original_send(raw)

    monkeypatch.setattr(responses, "send", hold_warmup)
    with client.websocket_connect(f"/ws/{path}", headers={"origin": "http://testserver"}) as ws:
        assert started.wait(2)
        ws.send_json({"type": "stop"})
        ws.portal.call(held.set)
        assert next_message(ws) == {"type": "ready"}
        assert next_message(ws) == {"type": "ended"}


def terminal_messages(ws):
    messages = []
    with pytest.raises(WebSocketDisconnect) as closed:
        while True:
            messages.append(next_message(ws))
    assert closed.value.code == 1011
    return messages


def commit_turns(ws, speech, items):
    previous = None
    for item in items:
        ws.send_bytes(b"\x00\x20" * 1600)
        ws.portal.call(speech.next_request, "input_audio_buffer.commit")
        ws.portal.call(
            speech.inbound.put,
            {
                "type": "input_audio_buffer.committed",
                "item_id": item,
                "previous_item_id": previous,
            },
        )
        previous = item


def transcription(item, kind, **data):
    return {
        "type": f"conversation.item.input_audio_transcription.{kind}",
        "item_id": item,
        **data,
    }


def reply_to_final(ws, responses, text):
    request = ws.portal.call(responses.next_request, "response.create")
    assert request["input"] == text and request["stream_id"].startswith("final_")
    ws.portal.call(
        responses.inbound.put,
        {
            "type": "response.completed",
            "stream_id": request["stream_id"],
            "response": response(en="EN " + text, ru="RU " + text),
        },
    )


@pytest.mark.parametrize("path", ["audio", "transcript"])
@pytest.mark.parametrize("stop_first", [False, True], ids=["listening", "draining"])
def test_translation_socket_loss_marks_each_admitted_final(
    openai_endpoints, monkeypatch, path, stop_first
):
    client, speech, responses = openai_endpoints
    texts = ["První.", "Znovu.", "Znovu.", "Poslední."]
    admitted = threading.Event()
    draining = threading.Event()
    submit = TranslationCoordinator.submit
    close = TranslationCoordinator.close

    def observe(coordinator, kind, text):
        accepted = submit(coordinator, kind, text)
        if accepted and kind == "final" and text == texts[-1]:
            admitted.set()
        return accepted

    def observe_close(coordinator):
        close(coordinator)
        draining.set()

    monkeypatch.setattr(TranslationCoordinator, "submit", observe)
    monkeypatch.setattr(TranslationCoordinator, "close", observe_close)
    with client.websocket_connect(f"/ws/{path}", headers={"origin": "http://testserver"}) as ws:
        assert next_message(ws) == {"type": "ready"}
        if path == "audio":
            items = ["a", "b", "c", "d"]
            commit_turns(ws, speech, items)
            for item, text in zip(items, texts, strict=True):
                ws.portal.call(speech.inbound.put, transcription(item, "completed", transcript=text))
        else:
            for text in texts:
                ws.send_json({"type": "final", "text": text})
        assert admitted.wait(2)
        reply_to_final(ws, responses, texts[0])
        assert next_message(ws) == {"type": "final", "en": "EN První.", "ru": "RU První."}
        assert ws.portal.call(responses.next_request, "response.create")["input"] == texts[1]
        if stop_first:
            ws.send_json({"type": "stop"})
            assert draining.wait(2)
        ws.portal.call(responses.close)
        messages = terminal_messages(ws)

    terminal = {"type": "error", "code": "openai_unavailable", "recoverable": True}
    gap = {"type": "error", "code": "translation_failed", "recoverable": True}
    assert messages == [terminal, gap, gap, gap]
    assert [r["input"] for r in responses.sent if r.get("generate") is not False] == texts[:2]


def test_failed_live_transcription_notifies_browser_before_finishing_accepted_audio(
    openai_endpoints, monkeypatch
):
    client, speech, responses = openai_endpoints
    write_started = threading.Event()
    release_write = asyncio.Event()
    queued_frame = b"\x00\x10" * 1600
    send_audio = OpenAIAudioSession.send_audio

    async def hold_queued_frame(session, frame):
        if frame == queued_frame:
            write_started.set()
            await release_write.wait()
        await send_audio(session, frame)

    monkeypatch.setattr(OpenAIAudioSession, "send_audio", hold_queued_frame)
    with client.websocket_connect("/ws/audio", headers={"origin": "http://testserver"}) as ws:
        assert next_message(ws) == {"type": "ready"}
        commit_turns(ws, speech, ["a", "b"])
        ws.send_bytes(queued_frame)
        assert write_started.wait(2)
        ws.portal.call(speech.inbound.put, transcription("a", "failed"))
        assert next_message(ws) == {"type": "interim_reset"}
        try:
            assert next_message(ws) == {
                "type": "error", "code": "openai_unavailable", "recoverable": True
            }
            ws.send_bytes(bytes(3200))
        finally:
            ws.portal.call(release_write.set)
        ws.portal.call(speech.next_request, "input_audio_buffer.commit")
        ws.portal.call(speech.inbound.put, {
            "type": "input_audio_buffer.committed", "item_id": "c", "previous_item_id": "b"
        })
        # Both the committed successor and the frame admitted before the failure survive.
        for item, text in (("b", "Druhá."), ("c", "Třetí.")):
            ws.portal.call(speech.inbound.put, transcription(item, "completed", transcript=text))
            reply_to_final(ws, responses, text)
        assert terminal_messages(ws) == [
            {"type": "final", "en": "EN " + text, "ru": "RU " + text}
            for text in ("Druhá.", "Třetí.")
        ]
    assert sum(r["type"] == "input_audio_buffer.append" for r in speech.sent) == 3


@pytest.mark.parametrize("path", ["audio", "transcript"])
@pytest.mark.parametrize(
    "failure",
    [
        None,
        ConnectionResetError(),
        {"type": "error", "error": {"code": "server_error"}},
        {
            "type": "error",
            "stream_id": "final_0",
            "error": {"code": "previous_response_not_found"},
        },
    ],
    ids=["idle-eof", "read-error", "connection-error", "lost-warmup"],
)
def test_responses_disconnect_stops_the_websocket_without_client_stop(
    openai_endpoints, monkeypatch, path, failure
):
    client, speech, responses = openai_endpoints
    # Bound the regression where a dead translation socket waits for the session limit.
    monkeypatch.setattr(main, "_SESSION_MAX_SECONDS", 2)
    release_close = asyncio.Event()
    if path == "audio":
        monkeypatch.setattr(speech, "close", release_close.wait)
    with client.websocket_connect(
        f"/ws/{path}", headers={"origin": "http://testserver"}
    ) as ws:
        assert next_message(ws) == {"type": "ready"}
        if path == "audio":
            commit_turns(ws, speech, ["a"])
        if failure is not None:
            if path == "audio":
                ws.portal.call(
                    speech.inbound.put,
                    transcription("a", "completed", transcript="Ano"),
                )
            else:
                ws.send_json({"type": "final", "text": "Ano"})
            assert (
                ws.portal.call(responses.next_request, "response.create")["input"]
                == "Ano"
            )
        ws.portal.call(responses.inbound.put, failure)
        assert next_message(ws) == {
            "type": "error",
            "code": "openai_unavailable",
            "recoverable": True,
        }
        if path == "audio":
            ws.send_bytes(b"\x00\x40" * 1600)
            ws.portal.call(release_close.set)
        else:
            ws.send_json({"type": "final", "text": "Pozdě"})
        gaps = terminal_messages(ws)
        assert gaps == (
            [{"type": "error", "code": "translation_failed", "recoverable": True}]
            if failure is not None else []
        )
    assert sum(e["type"] == "input_audio_buffer.append" for e in speech.sent) == (
        path == "audio"
    )
    creates = [e for e in responses.sent if e.get("generate") is not False]
    assert [e["input"] for e in creates] == ([] if failure is None else ["Ano"])


def test_responses_eof_while_stop_waits_for_audio_confirmation(openai_endpoints):
    client, speech, responses = openai_endpoints
    with client.websocket_connect(
        "/ws/audio", headers={"origin": "http://testserver"}
    ) as ws:
        assert next_message(ws) == {"type": "ready"}
        ws.send_bytes(bytes(3200))  # Silence has no natural commit before Stop.
        ws.send_json({"type": "stop"})
        ws.portal.call(speech.next_request, "input_audio_buffer.commit")
        started = time.monotonic()
        ws.portal.call(responses.close)
        assert next_message(ws) == {
            "type": "error",
            "code": "openai_unavailable",
            "recoverable": True,
        }
        assert time.monotonic() - started < 1
        assert terminal_messages(ws) == []


@pytest.mark.parametrize("successor", ["before-failure", "after-failure", "missing"])
def test_failed_realtime_turn_preserves_its_successor_during_stop(
    openai_endpoints, monkeypatch, successor
):
    client, speech, responses = openai_endpoints
    monkeypatch.setattr(
        main, "_FINAL_TRANSCRIPT_GRACE_SECONDS", 0.15 if successor == "missing" else 2
    )
    with client.websocket_connect(
        "/ws/audio", headers={"origin": "http://testserver"}
    ) as ws:
        assert next_message(ws) == {"type": "ready"}
        commit_turns(ws, speech, ["a", "b"])
        if successor != "before-failure":
            ws.send_json({"type": "stop"})
        completed = transcription("b", "completed", transcript="Druhá.")
        if successor == "before-failure":
            ws.portal.call(speech.inbound.put, completed)
            ws.portal.call(speech.inbound.put, completed)
        ws.portal.call(speech.inbound.put, transcription("a", "failed"))
        assert next_message(ws) == {"type": "interim_reset"}
        if successor == "after-failure":
            ws.portal.call(speech.inbound.put, completed)
        if successor != "missing":
            reply_to_final(ws, responses, "Druhá.")
        messages = terminal_messages(ws)
    expected = [{"type": "error", "code": "openai_unavailable", "recoverable": True}]
    if successor != "missing":
        expected.append({"type": "final", "en": "EN Druhá.", "ru": "RU Druhá."})
    assert sorted(messages, key=lambda m: m["type"]) == expected


def test_stop_retains_repeated_confirmed_items_while_the_translation_queue_is_full(
    openai_endpoints, monkeypatch
):
    client, speech, responses = openai_endpoints
    monkeypatch.setattr(google_audio, "MAX_FINAL_BACKLOG", 1)
    monkeypatch.setattr(main, "_FINAL_TRANSCRIPT_GRACE_SECONDS", 0.15)
    with client.websocket_connect("/ws/audio", headers={"origin": "http://testserver"}) as ws:
        assert next_message(ws) == {"type": "ready"}
        commit_turns(ws, speech, ["first", "queued", "gap", "b", "c"])
        ws.portal.call(speech.inbound.put, transcription("first", "completed", transcript="První."))
        first = ws.portal.call(responses.next_request, "response.create")
        assert first["input"] == "První."
        ws.portal.call(speech.inbound.put, transcription("queued", "completed", transcript="Další."))
        ws.send_json({"type": "stop"})
        for key in ("c", "b"):
            ws.portal.call(speech.inbound.put, transcription(key, "completed", transcript="Znovu."))
        ws.portal.call(speech.inbound.put, transcription("gap", "failed"))
        assert next_message(ws)["type"] == "interim_reset"
        # Keep the FIFO full through the Stop deadline. Both distinct repeats
        # are still required once the blocked first translation makes space.
        assert next_message(ws)["code"] == "openai_unavailable"
        ws.portal.call(responses.inbound.put, {
            "type": "response.completed", "stream_id": first["stream_id"],
            "response": response(en="EN První.", ru="RU První."),
        })
        for text in ("Další.", "Znovu.", "Znovu."):
            reply_to_final(ws, responses, text)
        assert terminal_messages(ws) == [
            {"type": "final", "en": "EN " + text, "ru": "RU " + text}
            for text in ("První.", "Další.", "Znovu.", "Znovu.")
        ]


@pytest.mark.parametrize(
    "shutdown,code",
    [("timeout", "transcription_incomplete"), ("eof", "openai_unavailable")],
)
def test_realtime_shutdown_preserves_only_confirmed_finals_in_commit_order(
    openai_endpoints, monkeypatch, shutdown, code
):
    client, speech, responses = openai_endpoints
    monkeypatch.setattr(main, "_FINAL_TRANSCRIPT_GRACE_SECONDS", 0.15)
    with client.websocket_connect(
        "/ws/audio", headers={"origin": "http://testserver"}
    ) as ws:
        assert next_message(ws) == {"type": "ready"}
        commit_turns(ws, speech, ["a", "b", "c", "d"])
        ws.send_json({"type": "stop"})
        for event in (
            transcription("a", "delta", delta="náhled"),
            transcription("d", "completed", transcript="Znovu."),
            transcription("orphan", "completed", transcript="Bez pořadí."),
            transcription("c", "completed", transcript="Mezi."),
            transcription("b", "completed", transcript="Znovu."),
            transcription("d", "completed", transcript="Znovu."),
        ):
            ws.portal.call(speech.inbound.put, event)
        if shutdown == "eof":
            ws.portal.call(speech.close)
        assert next_message(ws) == {"type": "error", "code": code, "recoverable": True}
        texts = ["Znovu.", "Mezi.", "Znovu."]
        for text in texts:
            reply_to_final(ws, responses, text)
        assert terminal_messages(ws) == [
            {"type": "final", "en": "EN " + text, "ru": "RU " + text} for text in texts
        ]


@pytest.mark.parametrize(
    ("path", "stop_first"),
    [("transcript", False), ("audio", False), ("audio", True)],
    ids=["transcript", "audio", "audio-stop"],
)
def test_stalled_interim_reset_cancels_the_session_and_releases_the_slot(
    openai_endpoints, monkeypatch, caplog, path, stop_first
):
    client, speech, responses = openai_endpoints
    released = threading.Event()
    audio_send_started = threading.Event()
    finishing = threading.Event()
    writes = []

    class Slot(threading.BoundedSemaphore):
        def release(self):
            super().release()
            released.set()

    original_send = main.WebSocket.send
    send_audio = OpenAIAudioSession.send_audio
    finish = main._finish_audio_session
    held_frame = b"\x00\x10" * 1600

    async def stalled_write(websocket, message):
        if message["type"] == "websocket.send":
            kind = json.loads(message["text"])["type"]
            writes.append(kind)
            if kind in {"interim_reset", "error"}:
                await asyncio.Event().wait()
        elif message["type"] == "websocket.close":
            writes.append("close")
        await original_send(websocket, message)

    async def block_audio(session, frame):
        if frame == held_frame:
            audio_send_started.set()
            await asyncio.Event().wait()
        await send_audio(session, frame)

    async def track_finish(*args):
        finishing.set()
        await finish(*args)

    slots = Slot(1)
    monkeypatch.setattr(main, "_audio_session_slots", slots)
    monkeypatch.setattr(main, "_BROWSER_SEND_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(main.WebSocket, "send", stalled_write)
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    if stop_first:
        monkeypatch.setattr(main, "_AUDIO_SEND_TIMEOUT_SECONDS", 10)
        monkeypatch.setattr(OpenAIAudioSession, "send_audio", block_audio)
        monkeypatch.setattr(main, "_finish_audio_session", track_finish)

    with client.websocket_connect(f"/ws/{path}", headers={"origin": "http://testserver"}) as ws:
        assert next_message(ws) == {"type": "ready"}
        try:
            if path == "audio":
                commit_turns(ws, speech, ["first", "draft"])
                ws.portal.call(
                    speech.inbound.put, transcription("first", "completed", transcript="První.")
                )
                ws.portal.call(speech.inbound.put, transcription("draft", "delta", delta="Návrh"))
            else:
                ws.send_json({"type": "final", "text": "První."})
            assert ws.portal.call(responses.next_request, "response.create")["input"] == "První."
            if stop_first:
                ws.send_bytes(held_frame)
                assert audio_send_started.wait(2)
                ws.send_json({"type": "stop"})
                assert finishing.wait(2)
            if path == "audio":
                ws.portal.call(
                    speech.inbound.put, transcription("draft", "completed", transcript="")
                )
            else:
                ws.send_json({"type": "interim", "text": ""})

            # Keep the read side open. The write timeout alone must release the slot.
            assert released.wait(2)
            assert writes[writes.index("interim_reset"):] == ["interim_reset"]
            assert slots.acquire(blocking=False)
            slots.release()
        finally:
            ws.close()
            assert released.wait(2)

    summary = diagnostic_records(caplog)[-1]
    assert summary["outcome"] == "client_disconnect"
    assert summary["final_cancelled"] == 1
    assert [r["input"] for r in responses.sent if r.get("generate") is not False] == ["První."]


def test_stalled_caption_write_releases_audio_slot_while_confirmed_tail_is_queued(
    openai_endpoints, monkeypatch
):
    client, speech, responses = openai_endpoints
    released, write_started = threading.Event(), threading.Event()

    class Slot(threading.BoundedSemaphore):
        def release(self):
            super().release()
            released.set()

    original_send = main.WebSocket.send_json

    async def stalled_final(websocket, payload, **kwargs):
        if payload["type"] == "final":
            write_started.set()
            await asyncio.Event().wait()
        await original_send(websocket, payload, **kwargs)

    monkeypatch.setattr(main, "_audio_session_slots", Slot(1))
    monkeypatch.setattr(main, "_BROWSER_SEND_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(main.WebSocket, "send_json", stalled_final)
    monkeypatch.setattr(google_audio, "MAX_FINAL_BACKLOG", 1)
    with client.websocket_connect("/ws/audio", headers={"origin": "http://testserver"}) as ws:
        assert next_message(ws) == {"type": "ready"}
        commit_turns(ws, speech, ["active", "queued", "missing", "confirmed"])
        ws.portal.call(speech.inbound.put, transcription("active", "completed", transcript="První."))
        first = ws.portal.call(responses.next_request, "response.create")
        ws.portal.call(speech.inbound.put, transcription("queued", "completed", transcript="Druhá."))
        ws.portal.call(speech.inbound.put, transcription("confirmed", "completed", transcript="Poslední."))
        ws.send_json({"type": "stop"})
        ws.portal.call(speech.close)
        assert next_message(ws)["code"] == "openai_unavailable"
        ws.portal.call(responses.inbound.put, {
            "type": "response.completed", "stream_id": first["stream_id"], "response": response(),
        })
        try:
            assert write_started.wait(2)
            assert released.wait(2)
        finally:
            ws.close()
        assert [e["input"] for e in responses.sent if e.get("generate") is not False] == ["První."]
