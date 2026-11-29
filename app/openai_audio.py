"""Manual OpenAI transcription turns over one server-owned Realtime socket."""

import asyncio
import base64
import json
import struct
import sys
from array import array
from collections import deque
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

from websockets.asyncio.client import ClientConnection
from websockets.exceptions import WebSocketException

from app import diagnostics
from app.endpoint_settings import EndpointSettings
from app.google_audio import (
    MAX_FINAL_BACKLOG,
    MAX_TRANSCRIPT_CHARS,
    AudioSegmenter,
    TranslationBacklogFull,
)
from app.openai_translation import OpenAIUnavailable, openai_socket, upstream_error

AudioEvent = tuple[Literal["interim", "final", "failed"], str]


class PCM24k:
    """Linear 3:2 interpolation. Retain phase and the last sample across frames."""

    def __init__(self):
        self.previous: int | None = None
        self.phase = 0

    def convert(self, pcm: bytes) -> bytes:
        output = array("h")
        for (sample,) in struct.iter_unpack("<h", pcm):
            previous = sample if self.previous is None else self.previous
            while self.phase < 3:
                output.append(
                    round((previous * (3 - self.phase) + sample * self.phase) / 3)
                )
                self.phase += 2
            self.phase -= 3
            self.previous = sample
        if sys.byteorder != "little":
            output.byteswap()
        return output.tobytes()


@dataclass
class _Item:
    draft: str = ""
    final: str | None = None
    committed: bool = False
    failed: bool = False


class OpenAIAudioSession:
    def __init__(self, socket: ClientConnection, settings: EndpointSettings):
        self.socket = socket
        self.segmenter = AudioSegmenter(settings)
        self.resampler = PCM24k()
        self.samples = 0
        self.submitted = self.finished = 0
        self.ending = False
        self.item_failed = False
        self.already_final = asyncio.Event()
        self.items: dict[str, _Item] = {}
        self.successors: dict[str | None, str] = {}
        self.recent = deque(maxlen=MAX_FINAL_BACKLOG * 2)
        self.previous_final: str | None = None
        self.preview: tuple[str, str] | None = None

    async def send(self, event: dict) -> None:
        try:
            await self.socket.send(json.dumps(event))
        except (OSError, WebSocketException):
            raise OpenAIUnavailable() from None

    async def configure(self) -> None:
        await self.send(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 24000},
                            "transcription": {
                                "model": "gpt-live-transcribe",
                                "languages": ["cs"],
                                "delay": "low",
                            },
                            "turn_detection": None,
                        }
                    },
                },
            }
        )
        while True:
            event = json.loads(await self.socket.recv())
            if event.get("type") in {
                "session.updated",
                "transcription_session.updated",
            }:
                return
            if event.get("type") == "error":
                raise upstream_error(event)

    async def append(self, data: bytes) -> None:
        await self.send(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(data).decode("ascii"),
            }
        )
        self.samples += len(data) // 2

    async def commit(self) -> None:
        if not self.samples:
            return
        if self.submitted - self.finished >= MAX_FINAL_BACKLOG:
            raise TranslationBacklogFull("Too many unconfirmed audio turns")
        # A short worklet tail is valid at Stop. Commit at least 100 ms of PCM.
        if self.samples < 2400:
            await self.append(bytes((2400 - self.samples) * 2))
        self.submitted += 1
        self.samples = 0
        await self.send({"type": "input_audio_buffer.commit"})

    async def send_audio(self, audio: bytes) -> None:
        await self.append(self.resampler.convert(audio))
        if self.segmenter.boundary_after(audio):
            await self.commit()

    async def end_input(self) -> None:
        await self.commit()
        self.ending = True
        if self.finished == self.submitted:
            # The last natural boundary already finished. Stop doesn't need to
            # wait for a network close handshake to confirm delivered captions.
            self.already_final.set()

    async def close(self) -> None:
        await self.socket.close()

    def drain_confirmed_finals(self) -> Iterator[str]:
        """After the reader stops, release completed successors across unresolved gaps."""
        previous = self.previous_final
        for _ in range(self.submitted - self.finished):
            key = self.successors.pop(previous, None)
            if key is None:
                break
            item = self.items.pop(key)
            previous = key
            if item.final and not item.failed:
                yield item.final

    def events(self, event: dict) -> Iterator[AudioEvent]:
        typ = event.get("type")
        if typ == "error":
            raise upstream_error(event)
        if typ not in {
            "input_audio_buffer.committed",
            "conversation.item.input_audio_transcription.delta",
            "conversation.item.input_audio_transcription.completed",
            "conversation.item.input_audio_transcription.failed",
        }:
            return
        key = event.get("item_id")
        if not isinstance(key, str) or not 0 < len(key) <= 256:
            raise OpenAIUnavailable()
        if key in self.recent:
            return
        item = self.items.setdefault(key, _Item())
        if len(self.items) > MAX_FINAL_BACKLOG + 1:
            raise TranslationBacklogFull("Too many unconfirmed transcript items")
        if typ == "input_audio_buffer.committed":
            if item.committed:
                return
            previous = event.get("previous_item_id")
            if previous is None:
                # Extend the known speech order for null or omitted predecessors.
                # Unrooted explicit links may have arrived ahead of this acknowledgement.
                previous = self.previous_final
                for _ in range(len(self.successors)):
                    if previous not in self.successors:
                        break
                    previous = self.successors[previous]
            if previous is not None and (
                not isinstance(previous, str) or len(previous) > 256
            ):
                raise OpenAIUnavailable()
            if previous == key or (
                previous in self.successors and self.successors[previous] != key
            ):
                raise OpenAIUnavailable()
            self.successors[previous] = key
            item.committed = True
        elif typ.endswith(".completed"):
            final = event.get("transcript")
            if not isinstance(final, str) or len(final) > MAX_TRANSCRIPT_CHARS:
                raise OpenAIUnavailable()
            if item.final is not None or item.failed:
                return
            item.final = final.strip()
            usage = event.get("usage")
            if isinstance(usage, dict):
                if usage.get("type") == "tokens":
                    diagnostics.event(
                        "transcription_usage",
                        input_tokens=usage.get("input_tokens"),
                        output_tokens=usage.get("output_tokens"),
                    )
                elif usage.get("type") == "duration":
                    seconds = usage.get("seconds")
                    if type(seconds) in {int, float} and 0 <= seconds <= 3600:
                        diagnostics.event(
                            "transcription_usage", audio_ms=round(1000 * seconds)
                        )
        elif typ.endswith(".failed"):
            if item.final is None:
                item.failed = True
        elif item.final is None and not item.failed:
            delta = event.get("delta")
            if (
                not isinstance(delta, str)
                or len(item.draft) + len(delta) > MAX_TRANSCRIPT_CHARS
            ):
                raise OpenAIUnavailable()
            item.draft += delta

        while (first := self.successors.get(self.previous_final)) is not None:
            candidate = self.items[first]
            if candidate.final is None and not candidate.failed:
                break
            if self.finished >= self.submitted:
                raise OpenAIUnavailable()
            had_preview = self.preview is not None and self.preview[0] == first
            self.preview = None
            if candidate.failed:
                self.item_failed = True
                yield "failed", ""
            elif candidate.final:
                yield "final", candidate.final
            elif had_preview:
                yield "interim", ""
            # The only consumer resumes this iterator after queue admission.
            # Keep the item rooted so shutdown can recover it if admission fails.
            del self.successors[self.previous_final], self.items[first]
            self.previous_final = first
            self.recent.append(first)
            self.finished += 1
        first = self.successors.get(self.previous_final)
        if first is None:
            first = self.preview[0] if self.preview else next(iter(self.items), None)
        if first is not None:
            candidate = self.items[first]
            preview = (first, candidate.draft.strip())
            if (
                not candidate.failed
                and candidate.final is None
                and preview[1]
                and preview != self.preview
            ):
                self.preview = preview
                yield "interim", preview[1]

    async def transcripts(self) -> AsyncIterator[AudioEvent]:
        stop = asyncio.create_task(self.already_final.wait())
        messages = aiter(self.socket)
        read = None
        try:
            while not self.already_final.is_set():
                read = asyncio.ensure_future(anext(messages))
                done, _ = await asyncio.wait(
                    {read, stop}, return_when=asyncio.FIRST_COMPLETED
                )
                if stop in done:
                    return
                for event in self.events(json.loads(read.result())):
                    yield event
                if self.ending and self.finished == self.submitted:
                    return
        except (StopAsyncIteration, OSError, WebSocketException):
            if not self.ending or self.finished != self.submitted:
                raise OpenAIUnavailable() from None
        finally:
            tasks = [stop] if read is None else [stop, read]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@asynccontextmanager
async def openai_audio_session(
    key: str, settings: EndpointSettings
) -> AsyncIterator[OpenAIAudioSession]:
    async with openai_socket(
        "wss://api.openai.com/v1/realtime?intent=transcription", key
    ) as socket:
        session = OpenAIAudioSession(socket, settings)
        await asyncio.wait_for(session.configure(), 15)
        yield session
