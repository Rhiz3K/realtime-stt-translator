"""Google audio transcription and paired translation with fixed models.

Each session uses a snapshot of the administrator's endpoint settings.
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
import time
from collections import deque
from dataclasses import dataclass
from typing import Awaitable, Callable, Literal, Protocol, TypedDict

from google.genai import types

from app import diagnostics
from app.endpoint_settings import DEFAULTS, EndpointSettings

TRANSCRIBE_MODEL = "gemini-3.5-transcribe-live"
INTERIM_TRANSLATION_MODEL = "gemini-3.1-flash-lite"
FINAL_TRANSLATION_MODEL = "gemini-3.5-flash-lite"

SOURCE_LANGUAGE = "cs-CZ"
AUDIO_MIME_TYPE = "audio/pcm;rate=16000"

# The browser emits exactly 100 ms frames (3,200 bytes), with one smaller tail
# frame on Stop.  Accepting larger frames would let a modified client purchase
# Google audio time faster than wall-clock time.
MAX_AUDIO_CHUNK_BYTES = 3_200
MAX_TRANSCRIPT_CHARS = DEFAULTS.max_transcript_chars
MAX_FINAL_BACKLOG = 32

# Do not reopen a manual activity while Google is still finalizing it. This
# acknowledgement gates the next activity only, never confirms a stream flush.
TURN_FINALIZATION_TIMEOUT_SECONDS = 1.0

# Translating every rapidly-changing ASR hypothesis wastes tokens and makes the
# UI flicker.  The first useful preview arrives quickly, then updates at most
# roughly once per second.  Finals always pre-empt this delay.
INTERIM_DEBOUNCE_SECONDS = 0.0
INTERIM_MIN_INTERVAL_SECONDS = 0.90


class TranslationPair(TypedDict):
    en: str
    ru: str


TranscriptKind = Literal["interim", "final"]
EmitJson = Callable[[dict[str, object]], Awaitable[None]]


TRANSLATION_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "en": {"type": "string"},
        "ru": {"type": "string"},
    },
    "required": ["en", "ru"],
    "additionalProperties": False,
}

TRANSLATION_INSTRUCTION = """\
Translate the supplied Czech speech transcript faithfully and naturally into
English and Russian. Return JSON with exactly two string fields: en and ru.
Preserve names, numbers, negation, intent, register, and formatting. Do not explain,
summarize, censor, or add facts. The text may be an unfinished live interim;
translate only the words present and never complete the speaker's thought.
"""


class TranslationFailure(RuntimeError):
    """The model did not return one valid English/Russian pair."""

    def __init__(self, message: str, code: str = "invalid_response") -> None:
        super().__init__(message)
        self.diagnostic_code = code


class TranslationBacklogFull(RuntimeError):
    """Final results cannot be dropped without corrupting the transcript."""


class PairTranslator(Protocol):
    async def translate(self, text: str, kind: TranscriptKind) -> TranslationPair: ...


def parse_translation_pair(value: object) -> TranslationPair:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise TranslationFailure(
                "invalid translation JSON", "invalid_json"
            ) from exc
    if not isinstance(value, dict) or set(value) != {"en", "ru"}:
        raise TranslationFailure("unexpected translation fields", "unexpected_fields")
    en, ru = _clean_text(value["en"]), _clean_text(value["ru"])
    if not en or not ru:
        raise TranslationFailure("empty translation", "empty_language")
    return {"en": en, "ru": ru}


def _is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    status = getattr(exc, "code", None)
    if not isinstance(status, int):
        status = getattr(exc, "status_code", None)
    return status in {408, 429} or (isinstance(status, int) and 500 <= status < 600)


def live_transcription_config() -> types.LiveConnectConfig:
    """Return the fixed, clean Czech live-transcription configuration."""

    return types.LiveConnectConfig(
        response_modalities=["TEXT"],
        # Explicit, serialized activity boundaries keep interim recognition
        # alive without relying on repeated hybrid audio_stream_end resets.
        realtime_input_config=types.RealtimeInputConfig(
            activity_handling="NO_INTERRUPTION",
            automatic_activity_detection=types.AutomaticActivityDetection(
                disabled=True,
            ),
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(
            language_codes=[SOURCE_LANGUAGE],
            mode="VERBATIM",
        ),
    )


class AudioSegmenter:
    """Request upstream finalization without dropping/replaying any PCM.

    This is a cheap endpoint hint, not an STT engine or a proof of silence.
    Only Google's final text is committed. Activity starts before the first
    PCM frame, including leading silence, so no prefix audio is clipped.
    Count samples rather than wall time so jitter cannot create extra turns.
    """

    def __init__(self, settings: EndpointSettings = DEFAULTS) -> None:
        self._settings = settings
        self._elapsed = 0.0
        self._quiet = 0.0
        self._envelope = 0.0
        self._active = False

    def boundary_after(self, audio: bytes) -> bool:
        duration = len(audio) / 32_000
        samples = len(audio) // 2
        if not samples:
            return False
        energy = sum(value * value for (value,) in struct.iter_unpack("<h", audio))
        rms = math.sqrt(energy / samples) / 32_768
        self._envelope = max(rms, self._envelope * math.exp(-duration / 3))
        threshold = max(0.003, min(0.04, self._envelope * 0.22))
        quiet = rms < threshold
        if not quiet:
            self._active = True
        if not self._active:
            return False
        self._elapsed += duration
        self._quiet = self._quiet + duration if quiet else 0.0
        pause = 0.2 if self._elapsed >= self._settings.segment_target_seconds else 0.4
        if self._elapsed + 1e-9 >= self._settings.segment_max_seconds or (
            self._elapsed >= self._settings.segment_min_seconds
            and self._quiet + 1e-9 >= pause
        ):
            self._elapsed = self._quiet = 0.0
            self._active = False
            return True
        return False


class GoogleAudioSession:
    """Ordered manual activities over one Google connection.

    The caller serializes send_audio/end_input and bounds transport sends.
    One concurrent receive iterator must stay alive to observe generation
    completion. Never reopen after a missing acknowledgement: fail visibly
    instead of silently accumulating one long turn or losing live previews.
    """

    def __init__(self, session: object, settings: EndpointSettings = DEFAULTS) -> None:
        self._session = session
        self._segmenter = AudioSegmenter(settings)
        self._activity_open = False
        self._turn_done = asyncio.Event()
        self._boundary_failed = False
        self._last_frame = False

    def finish_after_current_frame(self) -> None:
        """No later PCM needs a new activity. Wake a pending generation gate."""
        self._last_frame = True
        self._turn_done.set()

    async def send_audio(self, audio: bytes) -> None:
        if self._boundary_failed:
            raise TimeoutError("Previous audio activity did not finish")
        if not self._activity_open:
            await self._session.send_realtime_input(
                activity_start=types.ActivityStart()
            )
            self._activity_open = True
        await self._session.send_realtime_input(
            audio=types.Blob(data=audio, mime_type=AUDIO_MIME_TYPE)
        )
        if self._segmenter.boundary_after(audio):
            # Leave the guard set on *any* failure/cancellation, including a
            # blocked end send whose delivery cannot safely be retried.
            self._boundary_failed = True
            await self.end_input()
            if not self._last_frame:
                await asyncio.wait_for(
                    self._turn_done.wait(), timeout=TURN_FINALIZATION_TIMEOUT_SECONDS
                )
            self._boundary_failed = False

    async def end_input(self) -> None:
        # Stop sends at most one end for the current activity. It does NOT
        # await this per-turn signal as evidence that all input was processed.
        if self._activity_open:
            self._turn_done.clear()
            await self._session.send_realtime_input(activity_end=types.ActivityEnd())
            self._activity_open = False

    async def receive(self):
        async for message in self._session.receive():
            content = getattr(message, "server_content", None)
            if getattr(content, "generation_complete", False):
                self._turn_done.set()
            yield message

    async def close(self) -> None:
        await self._session.close()


def _clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def transcript_from_message(message: object) -> tuple[TranscriptKind, str] | None:
    """Extract one authoritative transcript event from a Live API message.

    A final wins if Google happens to put both fields in the same message.  This
    avoids paying for an interim translation that will be immediately replaced.
    """

    server_content = getattr(message, "server_content", None)
    if server_content is None:
        return None

    final = getattr(server_content, "input_transcription", None)
    final_text = _clean_text(getattr(final, "text", None))
    if final_text:
        return "final", final_text

    interim = getattr(server_content, "interim_input_transcription", None)
    interim_text = _clean_text(getattr(interim, "text", None))
    if interim_text:
        return "interim", interim_text
    return None


class GeminiPairTranslator:
    """Translate a Czech transcript into EN and RU in one structured call."""

    def __init__(self, async_client: object, settings: EndpointSettings = DEFAULTS) -> None:
        self._client = async_client
        self._settings = settings

    async def translate(self, text: str, kind: TranscriptKind) -> TranslationPair:
        model = (
            FINAL_TRANSLATION_MODEL if kind == "final" else INTERIM_TRANSLATION_MODEL
        )
        thinking = types.ThinkingConfig(thinking_level="MINIMAL")
        config = types.GenerateContentConfig(
            system_instruction=TRANSLATION_INSTRUCTION,
            # Both fixed models are Gemini 3.x: retain default sampling.
            # This is a ceiling, not reserved/billed output.  A generous final
            # limit prevents long utterances from becoming truncated JSON.
            max_output_tokens=8_192 if kind == "final" else 2_048,
            response_mime_type="application/json",
            response_json_schema=TRANSLATION_SCHEMA,
            thinking_config=thinking,
        )

        attempts = 2 if kind == "final" else 1
        for attempt in range(attempts):
            started = time.monotonic()
            response = None
            try:
                response = await asyncio.wait_for(
                    self._client.models.generate_content(
                        model=model,
                        contents=text,
                        config=config,
                    ),
                    timeout=self._settings.translation_timeout(kind),
                )
                usage = getattr(response, "usage_metadata", None)
                if usage is not None:
                    output_tokens = getattr(usage, "candidates_token_count", None)
                    thoughts = getattr(usage, "thoughts_token_count", None)
                    if type(output_tokens) is int and type(thoughts) is int:
                        output_tokens += thoughts
                    diagnostics.event(
                        "provider_usage",
                        model=model,
                        kind=kind,
                        input_tokens=getattr(usage, "prompt_token_count", None),
                        output_tokens=output_tokens,
                        cached_tokens=getattr(
                            usage, "cached_content_token_count", None
                        ),
                    )
                pair = self._parse_response(response)
                candidates = getattr(response, "candidates", None)
                reason = (
                    getattr(candidates[0], "finish_reason", None)
                    if candidates
                    else None
                )
                if getattr(reason, "value", reason) != "STOP":
                    raise TranslationFailure("translation did not finish")
                return pair
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failure = diagnostics.error_fields(exc)
                candidates = getattr(response, "candidates", None)
                finish_reason = (
                    getattr(candidates[0], "finish_reason", None)
                    if candidates
                    else None
                )
                diagnostics.event(
                    "translation_attempt_failed",
                    kind=kind,
                    model=model,
                    attempt=attempt + 1,
                    attempt_ms=max(0, round((time.monotonic() - started) * 1000)),
                    finish_reason=getattr(finish_reason, "value", finish_reason),
                    **failure,
                )
                if attempt + 1 >= attempts or not _is_transient_error(exc):
                    raise
                diagnostics.count("retries")
                diagnostics.event(
                    "translation_retry",
                    kind=kind,
                    model=model,
                    attempt=attempt + 2,
                    **failure,
                )
                # Retry only a committed final.  Retrying speculative interims
                # costs money and usually returns after a newer hypothesis.
                await asyncio.sleep(0.20)

        raise TranslationFailure("translation attempts exhausted")  # pragma: no cover

    @staticmethod
    def _parse_response(response: object) -> TranslationPair:
        value = getattr(response, "parsed", None)
        if hasattr(value, "model_dump"):
            value = value.model_dump()
        if not isinstance(value, dict):
            raw = getattr(response, "text", None)
            if not isinstance(raw, str):
                raise TranslationFailure(
                    "translation response has no JSON text", "missing_json"
                )
            value = raw
        return parse_translation_pair(value)


@dataclass(frozen=True, slots=True)
class _TranslationWork:
    kind: TranscriptKind
    text: str
    revision: int
    segment: int
    eligible_at: float | None
    received_at: float


@dataclass(frozen=True, slots=True)
class _CachedPreview:
    segment: int
    text: str
    pair: TranslationPair
    queue_ms: int
    translation_ms: int


class _LatestTranslationQueue:
    """Keep only the newest interim while never dropping committed finals."""

    def __init__(self) -> None:
        self._finals: deque[_TranslationWork] = deque()
        self._interim: _TranslationWork | None = None
        self._event = asyncio.Event()
        self.final_limit = MAX_FINAL_BACKLOG
        self._closed = False
        self.revision = 0
        self.segment = 0

    @property
    def pending_finals(self) -> int:
        return len(self._finals)

    def put(
        self, kind: TranscriptKind, text: str, eligible_at: float | None = None
    ) -> _TranslationWork:
        if self._closed:
            raise RuntimeError("translation queue is closed")
        if kind == "final" and len(self._finals) >= self.final_limit:
            raise TranslationBacklogFull("final translation backlog is full")
        self.revision += 1
        work = _TranslationWork(
            kind=kind,
            text=text,
            revision=self.revision,
            segment=self.segment,
            eligible_at=eligible_at,
            received_at=time.monotonic(),
        )
        if kind == "final":
            self._interim = None
            self._finals.append(work)
            self.segment += 1
        else:
            self._interim = work
        self._event.set()
        return work

    async def get(self) -> _TranslationWork | None:
        while True:
            if self._finals:
                return self._finals.popleft()
            if self._interim is not None:
                work = self._interim
                self._interim = None
                return work
            if self._closed:
                return None
            self._event.clear()
            await self._event.wait()

    def clear_interim(self) -> None:
        self.revision += 1
        self._interim = None

    def close(self) -> None:
        self._closed = True
        self._interim = None
        self._event.set()


class TranslationCoordinator:
    """Cost-aware latest-interim/final translation actor for one audio session."""

    def __init__(
        self,
        translator: PairTranslator,
        emit: EmitJson,
        report: EmitJson | None = None,
        *,
        settings: EndpointSettings = DEFAULTS,
    ) -> None:
        self.settings = settings
        self._translator = translator
        self.disconnected: asyncio.Future[Exception] | None = getattr(
            translator, "disconnected", None
        )
        self._emit = emit
        self._report = report
        self._hypotheses = 0
        self._finals_received = 0
        self._finals_reported = 0
        self._audio_started_at: float | None = None
        self._first_stt_ms: int | None = None
        self._queue = _LatestTranslationQueue()
        self._active_interim: asyncio.Task[None] | None = None
        self._active_interim_in_flight = False
        self._active_work: _TranslationWork | None = None
        self._interim_operation: asyncio.Task | None = None
        self._promoted = False
        self._can_reuse = getattr(translator, "interim_matches_final", False)
        self._cached: _CachedPreview | None = None
        self._withdrawn_revision = 0
        self._last_interim_text = ""
        self._last_interim_started_at = float("-inf")
        self._interim_deadline: float | None = None
        self._latest_final_revision = 0
        self._closing = False

    def note_audio(self) -> None:
        if self._audio_started_at is None:
            self._audio_started_at = time.monotonic()

    def connection_error(self) -> Exception | None:
        if self.disconnected is not None and self.disconnected.done():
            return self.disconnected.result()
        return None

    @property
    def has_input(self) -> bool:
        """Whether any audio was attempted or a transcript was received.

        Check actual input, not rounded UI seconds or detected speech: even a
        short/silent frame may still have an unconfirmed upstream result.
        """
        return (
            self._audio_started_at is not None
            or self._hypotheses > 0
            or self._finals_received > 0
        )

    async def _telemetry(
        self, kind: TranscriptKind, stage: str, **timings: int
    ) -> None:
        if self._report is not None:
            await self._report(
                {
                    "type": "telemetry",
                    "kind": kind,
                    "stage": stage,
                    "hypotheses": self._hypotheses,
                    "finals_received": self._finals_received,
                    "first_stt_ms": self._first_stt_ms,
                    **timings,
                }
            )

    def submit(self, kind: TranscriptKind, text: str) -> bool:
        text = text.strip()
        if not text:
            return False
        if self._first_stt_ms is None and self._audio_started_at is not None:
            self._first_stt_ms = max(
                0, round((time.monotonic() - self._audio_started_at) * 1000)
            )
        if kind == "interim":
            self._hypotheses += 1
        else:
            work = self._queue.put(kind, text)
            self._finals_received += 1
        diagnostics.transcript(kind, len(text), self._first_stt_ms)
        if kind == "interim" and len(text) > MAX_TRANSCRIPT_CHARS:
            text = text[:MAX_TRANSCRIPT_CHARS]
        if kind == "interim" and text == self._last_interim_text:
            return False

        if kind == "interim":
            self._last_interim_text = text
            # Preserve the first pending hypothesis' deadline across rapid
            # replacements. This is a throttle with latest-value coalescing,
            # not a trailing debounce that can starve continuous speech.
            if self._interim_deadline is None:
                now = time.monotonic()
                self._interim_deadline = max(
                    now + INTERIM_DEBOUNCE_SECONDS,
                    self._last_interim_started_at + INTERIM_MIN_INTERVAL_SECONDS,
                )
            work = self._queue.put(kind, text, self._interim_deadline)
        else:
            self._last_interim_text = ""
            self._interim_deadline = None
            self._last_interim_started_at = float("-inf")
            self._latest_final_revision = work.revision
        if self._active_interim and not self._active_interim.done():
            # Replacing a sleeping debounce is free. Once a paid request is in
            # flight, keep it as the periodic snapshot and retain just the
            # newest pending interim. A committed final always pre-empts it.
            if (
                kind == "final"
                and self._can_reuse
                and self._active_interim_in_flight
                and self._active_work is not None
                and self._active_work.revision > self._withdrawn_revision
                and (self._active_work.segment, self._active_work.text)
                == (work.segment, text)
            ):
                self._promoted = True
            elif not self._promoted and (
                kind == "final" or not self._active_interim_in_flight
            ):
                self._cancel_speculation()
        return True

    def _cancel_speculation(self) -> None:
        # Socket sends and telemetry share the actor, but a replacement may only
        # cancel the debounce or model call, never a partially completed write.
        if self._interim_operation is not None:
            self._interim_operation.cancel()

    async def _speculate(self, operation):
        self._interim_operation = asyncio.create_task(operation)
        try:
            return await self._interim_operation
        finally:
            self._interim_operation = None

    def clear_interim(self) -> None:
        """Withdraw a browser hypothesis without discarding committed finals."""
        diagnostics.count("interim_withdrawn")
        self._queue.clear_interim()
        self._withdrawn_revision = self._queue.revision
        if (
            not self._promoted
            and self._cached
            and self._cached.segment == self._queue.segment
        ):
            self._cached = None
        self._last_interim_text = ""
        self._interim_deadline = None
        if (
            self._active_interim
            and not self._active_interim.done()
            and not self._promoted
        ):
            self._cancel_speculation()

    async def withdraw(self) -> None:
        self.clear_interim()
        await self._emit({"type": "interim_reset"})

    def accept_confirmed_tail(self, texts: tuple[str, ...]) -> None:
        # Intake has stopped. Transfer the provider's already bounded window
        # without depending on a worker that may have lost its browser connection.
        self._queue.final_limit = 3 * MAX_FINAL_BACKLOG
        for text in texts:
            self.submit("final", text)

    def submit_stopping_final(self, text: str) -> None:
        # Reserve one more window for confirmations while waiting for upstream EOF.
        # One FIFO keeps receipt times and lets the worker consume every available item.
        self._queue.final_limit = 2 * MAX_FINAL_BACKLOG
        self.submit("final", text)

    def stop_previews(self) -> None:
        self._closing = True
        self._interim_deadline = None
        if (
            self._active_interim
            and not self._active_interim.done()
            and not self._promoted
        ):
            self._cancel_speculation()

    def close(self) -> None:
        self.stop_previews()
        self._queue.close()

    async def run(self) -> None:
        while (work := await self._queue.get()) is not None:
            # The child task inherits the ID; concurrent sessions remain isolated.
            with diagnostics.work(work.revision):
                task = asyncio.create_task(self._process(work))
            if work.kind == "interim":
                self._active_interim = task
                self._active_work = work
            try:
                await task
            except asyncio.CancelledError:
                # A replacement may cancel a sleeping debounce; a final also
                # cancels an in-flight interim. Propagate actor shutdown.
                if asyncio.current_task() and asyncio.current_task().cancelling():
                    task.cancel()
                    raise
            finally:
                if self._active_interim is task:
                    self._active_interim = None
                    self._active_work = None
                    self._promoted = False

    async def _process(self, work: _TranslationWork) -> None:
        if work.kind == "final":
            cached, self._cached = self._cached, None
            if cached and cached.segment == work.segment and cached.text == work.text:
                diagnostics.count("final_reused")
                diagnostics.event("translation_reused", kind="final")
                await self._publish(
                    "final", cached.pair, cached.queue_ms, cached.translation_ms
                )
                return
        if self.connection_error() is not None:
            return
        if work.kind == "interim":
            if self._closing:
                return
            deadline = work.eligible_at or time.monotonic()
            delay = deadline - time.monotonic()
            if delay > 0:
                await self._speculate(asyncio.sleep(delay))
            if work.revision != self._queue.revision or self._closing:
                return
            self._last_interim_started_at = time.monotonic()
            if self._interim_deadline == work.eligible_at:
                self._interim_deadline = None

        if work.kind == "interim":
            self._active_interim_in_flight = True
        try:
            queue_ms = max(0, round((time.monotonic() - work.received_at) * 1000))
            await self._telemetry(work.kind, "translating", queue_ms=queue_ms)
            if work.kind == "interim" and not self._promoted and (
                self._closing
                or work.revision <= max(self._withdrawn_revision, self._latest_final_revision)
            ):
                return
            started_at = time.monotonic()
            queue_ms = max(0, round((started_at - work.received_at) * 1000))
            diagnostics.count(f"{work.kind}_started")
            diagnostics.event(
                "translation_started",
                kind=work.kind,
                input_chars=len(work.text),
                model=getattr(self._translator, "model", None)
                or (
                    FINAL_TRANSLATION_MODEL
                    if work.kind == "final"
                    else INTERIM_TRANSLATION_MODEL
                ),
                timeout_ms=round(1000 * self.settings.translation_timeout(work.kind)),
                queue_ms=queue_ms,
                pending_finals=self._queue.pending_finals,
            )
            try:
                if work.kind == "interim":
                    pair = await self._speculate(
                        self._translator.translate(work.text, work.kind)
                    )
                else:
                    pair = await self._translator.translate(work.text, work.kind)
            except asyncio.CancelledError:
                diagnostics.count(f"{work.kind}_cancelled")
                cancel_reason = "actor_cancelled"
                if self._closing:
                    cancel_reason = "session_shutdown"
                elif work.revision < self._latest_final_revision:
                    cancel_reason = "final_preempted"
                elif work.revision < self._queue.revision:
                    cancel_reason = "interim_withdrawn"
                diagnostics.event(
                    "translation_cancelled",
                    kind=work.kind,
                    cancel_reason=cancel_reason,
                    translation_ms=max(
                        0, round((time.monotonic() - started_at) * 1000)
                    ),
                )
                raise
            except Exception as exc:
                diagnostics.count(f"{work.kind}_failed")
                diagnostics.event(
                    "translation_failed",
                    kind=work.kind,
                    queue_ms=queue_ms,
                    translation_ms=max(
                        0, round((time.monotonic() - started_at) * 1000)
                    ),
                    **diagnostics.error_fields(exc),
                )
                if self.connection_error() is not None:
                    return
                if work.kind == "interim" and (
                    self._closing
                    or work.revision
                    <= max(self._withdrawn_revision, self._latest_final_revision)
                ):
                    return
                await self._emit_failure(work.kind)
                await self._telemetry(work.kind, "failed", queue_ms=queue_ms)
                return

            translation_ms = max(0, round((time.monotonic() - started_at) * 1000))
            diagnostics.count(f"{work.kind}_succeeded")
            diagnostics.event(
                "translation_succeeded",
                kind=work.kind,
                translation_ms=translation_ms,
                queue_ms=queue_ms,
            )
            if work.kind == "interim":
                if self._can_reuse and (
                    self._promoted or work.revision > self._withdrawn_revision
                ):
                    self._cached = _CachedPreview(
                        work.segment, work.text, pair, queue_ms, translation_ms
                    )
                if self._closing or work.revision <= max(
                    self._withdrawn_revision, self._latest_final_revision
                ):
                    return
            await self._publish(work.kind, pair, queue_ms, translation_ms)
        finally:
            if work.kind == "interim":
                self._active_interim_in_flight = False

    async def _emit_failure(self, kind: TranscriptKind) -> None:
        await self._emit(
            {
                "type": "error",
                "code": "translation_failed" if kind == "final" else "interim_translation_failed",
                "recoverable": True,
            }
        )
        if kind == "final":
            self._finals_reported += 1

    async def report_missing_finals(self) -> None:
        # Called after the FIFO is closed and drained. A lost transport leaves
        # a suffix of admitted finals without either a pair or a failure row.
        for _ in range(self._finals_received - self._finals_reported):
            await self._emit_failure("final")

    async def _publish(
        self, kind: TranscriptKind, pair: TranslationPair, queue_ms: int, translation_ms: int
    ) -> None:
        await self._emit({"type": kind, "en": pair["en"], "ru": pair["ru"]})
        if kind == "final":
            self._finals_reported += 1
        await self._telemetry(
            kind, "translated", queue_ms=queue_ms, translation_ms=translation_ms
        )
