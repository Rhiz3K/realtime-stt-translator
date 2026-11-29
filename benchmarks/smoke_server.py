"""Clearly separated offline smoke ASGI wrapper around the real ``app.main:app``.

Patches only the upstream Google/OpenAI provider edges so ``--smoke`` exercises the
real ``/ws/audio`` handler, ``AudioSegmenter``, ``TranslationCoordinator``,
``diagnostics``, and Playwright Chromium DOM rendering with zero paid API calls.
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
from contextlib import asynccontextmanager
from types import SimpleNamespace

from google.genai import errors as genai_errors

from app import diagnostics, main
from app.endpoint_settings import DEFAULTS, EndpointSettings
from app.google_audio import AudioSegmenter
from app.openai_translation import MODEL as OPENAI_MODEL

SMOKE_CLIP_ID = "1827"
_SMOKE_INTERIM_CS = "Kůra je silná přibližně 70 km"
_SMOKE_FINAL_CS = (
    "Kůra je silná přibližně 70 km na přivrácené straně a okolo 100 km na odvrácené straně."
)
_SMOKE_PAIRS = {
    _SMOKE_INTERIM_CS: {
        "en": "The crust is approximately 70 km thick",
        "ru": "Кора имеет толщину примерно 70 км",
    },
    _SMOKE_FINAL_CS: {
        "en": "The crust is approximately 70 km thick on the near side and around 100 km on the far side.",
        "ru": "Кора имеет толщину примерно 70 км на видимой стороне и около 100 км на обратной стороне.",
    },
}
# Fixed latency exercises ordering in every configuration.
_TRANSLATION_DELAY = 0.10


class _FakeGoogleEOF(genai_errors.APIError):
    def __init__(self) -> None:
        self.code = self.status_code = 1000
        Exception.__init__(self, "EOF")


class _FakeGeminiClient:
    def __init__(self) -> None:
        self.models = self

    async def generate_content(self, *, model: str, contents: str, config: object):
        await asyncio.sleep(_TRANSLATION_DELAY)
        pair = _SMOKE_PAIRS.get(contents, _SMOKE_PAIRS[_SMOKE_FINAL_CS])
        return SimpleNamespace(
            text=json.dumps(pair, ensure_ascii=False),
            usage_metadata=SimpleNamespace(
                prompt_token_count=96,
                candidates_token_count=32,
                thoughts_token_count=4,
                cached_content_token_count=None,
            ),
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )

    async def aclose(self) -> None:
        return None


class _FakeOpenAITranslator:
    model = OPENAI_MODEL
    interim_matches_final = True

    def __init__(self, mode: str) -> None:
        self._mode = mode

    async def translate(self, text: str, kind: str) -> dict[str, str]:
        await asyncio.sleep(_TRANSLATION_DELAY)
        pair = _SMOKE_PAIRS.get(text, _SMOKE_PAIRS[_SMOKE_FINAL_CS])
        diagnostics.event(
            "provider_usage",
            model=OPENAI_MODEL,
            kind=kind,
            input_tokens=92,
            output_tokens=32,
            cached_tokens=64 if self._mode == "websocket" else 0,
        )
        return dict(pair)


class _FakeAudioStream:
    def __init__(self, settings: EndpointSettings) -> None:
        self._seg = AudioSegmenter(settings)
        self._delay = 0.10
        self._q: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()
        self._tasks: list[asyncio.Task[None]] = []
        self._active = 0
        self._finalized = False

    def _emit_later(self, kind: str, text: str) -> None:
        async def _send() -> None:
            await asyncio.sleep(self._delay)
            await self._q.put((kind, text))

        self._tasks.append(asyncio.create_task(_send()))

    async def send_audio(self, audio: bytes) -> None:
        vals = struct.unpack_from(f"<{len(audio) // 2}h", audio, 0)
        rms = math.sqrt(sum(v * v for v in vals) / max(1, len(vals))) / 32768.0
        if rms >= 0.01:
            self._active += 1
            if self._active == 2:
                self._emit_later("interim", _SMOKE_INTERIM_CS)
        if self._seg.boundary_after(audio) and not self._finalized:
            self._finalized = True
            self._emit_later("final", _SMOKE_FINAL_CS)

    async def end_input(self) -> None:
        if not self._finalized and self._active > 0:
            self._finalized = True
            self._emit_later("final", _SMOKE_FINAL_CS)
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._tasks.clear()
        await self._q.put(None)

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        await self._q.put(None)

    async def receive(self):
        while (item := await self._q.get()) is not None:
            kind, text = item
            yield SimpleNamespace(
                server_content=SimpleNamespace(
                    input_transcription=SimpleNamespace(text=text) if kind == "final" else None,
                    interim_input_transcription=(
                        SimpleNamespace(text=text) if kind == "interim" else None
                    ),
                    generation_complete=(kind == "final"),
                )
            )
        raise _FakeGoogleEOF()

    async def transcripts(self):
        while (item := await self._q.get()) is not None:
            yield item


def _install() -> None:
    main.AUTH_ENABLED = False
    if main.CAPTION_PROVIDER == "openai":
        main.OPENAI_API_KEY = "offline-smoke-fixture-not-a-real-key"
    else:
        main.GEMINI_API_KEY = "offline-smoke-fixture-not-a-real-key"

    @asynccontextmanager
    async def _google_live(_client: object, settings: EndpointSettings = DEFAULTS):
        await asyncio.sleep(0.03)
        yield _FakeAudioStream(settings)

    @asynccontextmanager
    async def _openai_tr(_key: str, mode: str, _settings: EndpointSettings):
        await asyncio.sleep(0.03)
        yield _FakeOpenAITranslator(mode)

    @asynccontextmanager
    async def _openai_audio(_key: str, settings: EndpointSettings):
        yield _FakeAudioStream(settings)

    main._create_google_client = lambda: SimpleNamespace(aio=_FakeGeminiClient())
    main._connect_google_live = _google_live
    main.openai_translator = _openai_tr
    main.openai_audio_session = _openai_audio


_install()
app = main.app
