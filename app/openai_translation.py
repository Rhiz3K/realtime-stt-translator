"""Server-side Responses transports for atomic Czech-to-EN/RU captions."""

import asyncio
import json
import time
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager, suppress

import httpx
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import InvalidStatus, WebSocketException

from app import diagnostics
from app.endpoint_settings import EndpointSettings
from app.google_audio import (
    TRANSLATION_INSTRUCTION,
    TRANSLATION_SCHEMA,
    TranscriptKind,
    TranslationFailure,
    TranslationPair,
    _is_transient_error,
    parse_translation_pair,
)

MODEL = "gpt-6-luna"
RESPONSES_URL = "https://api.openai.com/v1/responses"
MAX_ACTIVE_RESPONSES = 16
_HTTP_TRAILER_GRACE_SECONDS = 0.1


class OpenAIUnavailable(RuntimeError):
    def __init__(self, status: int | None = None):
        super().__init__("OpenAI request failed")
        self.status_code = status


@asynccontextmanager
async def openai_socket(url: str, key: str) -> AsyncIterator[ClientConnection]:
    try:
        socket = await connect(
            url,
            additional_headers={"Authorization": f"Bearer {key}"},
            open_timeout=15,
            close_timeout=2,
            max_size=2**20,
        )
    except InvalidStatus as exc:
        raise OpenAIUnavailable(exc.response.status_code) from None
    except TimeoutError:
        raise
    except (OSError, WebSocketException):
        raise OpenAIUnavailable() from None
    try:
        yield socket
    except WebSocketException:
        raise OpenAIUnavailable() from None
    finally:
        try:
            await asyncio.wait_for(socket.close(), 2)
        except (OSError, WebSocketException) as exc:
            diagnostics.event("upstream_close_failed", **diagnostics.error_fields(exc))


def upstream_error(event: dict) -> OpenAIUnavailable:
    error = event.get("error")
    response = event.get("response")
    if isinstance(response, dict) and (not isinstance(error, dict) or not error):
        error = response.get("error")
    if not isinstance(error, dict):
        error = {}
    status = event.get("status") or error.get("status")
    if type(status) is int and 400 <= status <= 599:
        return OpenAIUnavailable(status)
    if error.get("code") in ("rate_limit_exceeded", "insufficient_quota"):
        return OpenAIUnavailable(429)
    return OpenAIUnavailable(
        503 if error.get("code") in ("server_error", "internal_error") else 400
    )


def _response_event(raw: str | bytes) -> dict:
    try:
        event = json.loads(raw)
    except (ValueError, RecursionError):
        raise TranslationFailure(
            "invalid response event JSON", "invalid_json"
        ) from None
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        raise TranslationFailure("invalid response event")
    return event


def response_body(text: str) -> dict:
    return {
        "model": MODEL,
        "service_tier": "fast",
        "reasoning": {"effort": "none"},
        "instructions": TRANSLATION_INSTRUCTION,
        "input": text,
        "store": False,
        "max_output_tokens": 8192,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "caption_pair",
                "strict": True,
                "schema": TRANSLATION_SCHEMA,
            }
        },
    }


def validated_response(response: dict) -> TranslationPair:
    if response.get("status") != "completed":
        raise TranslationFailure("incomplete translation")
    texts = []
    output = response.get("output", [])
    if not isinstance(output, list):
        raise TranslationFailure("invalid translation output")
    for item in output:
        if not isinstance(item, dict):
            raise TranslationFailure("invalid translation item")
        if item.get("type") != "message":
            continue
        content = item.get("content", [])
        if not isinstance(content, list):
            raise TranslationFailure("invalid translation content")
        for part in content:
            if (
                not isinstance(part, dict)
                or part.get("type") != "output_text"
                or not isinstance(part.get("text"), str)
            ):
                raise TranslationFailure("translation was refused or incomplete")
            texts.append(part["text"])
    if not texts:
        raise TranslationFailure("missing translation", "missing_json")
    return parse_translation_pair("".join(texts))


class ResponsesHTTP:
    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self._tails: set[asyncio.Task[None]] = set()

    async def _response(self, body: dict) -> AsyncGenerator[dict, None]:
        async with self.client.stream(
            "POST", RESPONSES_URL, json={**body, "stream": True}
        ) as response:
            if response.status_code != 200:
                raise OpenAIUnavailable(response.status_code)
            data = []
            lines = response.aiter_lines()
            async for line in lines:
                if line.startswith("data:"):
                    data.append(line[5:].lstrip(" "))
                elif not line and data:
                    payload = "\n".join(data)
                    data.clear()
                    if payload == "[DONE]":
                        continue
                    event = _response_event(payload)
                    if event.get("type") == "response.completed":
                        completed = event.get("response")
                        if not isinstance(completed, dict):
                            raise TranslationFailure("missing completed response")
                        yield completed
                        # Only connection reuse still depends on the HTTP trailer.
                        async for _ in lines:
                            pass
                        return
                    if event.get("type") in {"error", "response.failed"}:
                        raise upstream_error(event)
                    if event.get("type") == "response.incomplete":
                        raise TranslationFailure("incomplete translation")
        raise OpenAIUnavailable()

    async def _drain(self, stream: AsyncGenerator[dict, None]) -> None:
        try:
            async with asyncio.timeout(_HTTP_TRAILER_GRACE_SECONDS):
                await anext(stream, None)
        except (TimeoutError, httpx.HTTPError) as exc:
            diagnostics.event("upstream_close_failed", **diagnostics.error_fields(exc))
        finally:
            await stream.aclose()

    async def create(self, body: dict, kind: TranscriptKind) -> dict:
        if self._tails:
            # Allow a clean HTTP/1.1 connection back into the pool before reuse.
            # A slow trailer is closed within the drain's own deadline.
            await asyncio.wait(self._tails.copy())
        stream = self._response(body)
        result = await anext(stream)
        task = asyncio.create_task(self._drain(stream))
        self._tails.add(task)
        task.add_done_callback(self._tails.discard)
        return result

    async def close(self) -> None:
        if self._tails:
            await asyncio.gather(*self._tails)


class ResponsesSocket:
    """Keep each lane reserved until its terminal event, including cancelled previews."""

    def __init__(self, socket):
        self.socket = socket
        self.pending: dict[str, asyncio.Future[dict]] = {}
        self.parent: str | None = None
        self.disconnected: asyncio.Future[OpenAIUnavailable] = (
            asyncio.get_running_loop().create_future()
        )

    def _disconnect(self, error: OpenAIUnavailable) -> None:
        if not self.disconnected.done():
            self.disconnected.set_result(error)
        for future in self.pending.values():
            if not future.done():
                future.set_exception(error)
        self.pending.clear()

    async def receive(self) -> None:
        error = OpenAIUnavailable()
        try:
            async for raw in self.socket:
                event = _response_event(raw)
                typ = event.get("type")
                if typ not in {
                    "response.completed",
                    "response.failed",
                    "response.incomplete",
                    "error",
                }:
                    continue
                lane = event.get("stream_id")
                details = event.get("error")
                if typ == "response.failed" and isinstance(event.get("response"), dict):
                    details = event["response"].get("error")
                # Every caption uses the same warmed parent. Losing it invalidates
                # the next request on every lane as well.
                if (
                    isinstance(details, dict)
                    and details.get("code") == "previous_response_not_found"
                ):
                    raise upstream_error(event)
                if not lane and typ == "error":
                    raise upstream_error(event)
                future = self.pending.pop(lane, None)
                if future is None or future.done():
                    continue
                if typ == "response.completed":
                    response = event.get("response")
                    if isinstance(response, dict):
                        future.set_result(response)
                    else:
                        future.set_exception(OpenAIUnavailable())
                elif typ == "response.incomplete":
                    future.set_exception(TranslationFailure("incomplete translation"))
                else:
                    future.set_exception(upstream_error(event))
        except OpenAIUnavailable as exc:
            error = exc
        except (WebSocketException, OSError, TranslationFailure, TypeError):
            pass
        finally:
            self._disconnect(error)

    async def request(self, lane: str, fields: dict) -> dict:
        if self.disconnected.done() or len(self.pending) >= MAX_ACTIVE_RESPONSES:
            raise OpenAIUnavailable()
        future = asyncio.get_running_loop().create_future()
        self.pending[lane] = future
        try:
            await self.socket.send(
                json.dumps({"type": "response.create", "stream_id": lane, **fields})
            )
        except (OSError, WebSocketException):
            self._disconnect(OpenAIUnavailable())
        except BaseException:
            # A cancelled write may already have reached the provider. Keep the
            # lane reserved so that its reply cannot resolve a newer request.
            if not future.cancel() and not future.cancelled():
                # The reader may have already delivered a terminal error.
                future.exception()
            raise
        return await future

    async def warmup(self) -> None:
        body = response_body("")
        response = await self.request(
            "warmup", {**body, "input": [], "generate": False}
        )
        parent = response.get("id")
        if not isinstance(parent, str) or not parent:
            raise OpenAIUnavailable()
        self.parent = parent

    async def create(self, body: dict, kind: TranscriptKind) -> dict:
        # Responses allows 32 distinct lane names in the life of a socket. A
        # stable warmup lane plus 15 per kind leaves the parent cached and lets
        # a corrected final start while a cancelled preview is still running.
        for index in range(MAX_ACTIVE_RESPONSES - 1):
            lane = f"{kind}_{index}"
            if lane not in self.pending:
                return await self.request(
                    lane, {**body, "previous_response_id": self.parent}
                )
        raise OpenAIUnavailable()


class OpenAIPairTranslator:
    model = MODEL
    # Both kinds use exactly the same model, schema, instructions and source context.
    interim_matches_final = True

    def __init__(self, transport, settings: EndpointSettings):
        self.transport = transport
        self.settings = settings
        self.disconnected = getattr(transport, "disconnected", None)

    async def translate(self, text: str, kind: TranscriptKind) -> TranslationPair:
        attempts = 2 if kind == "final" else 1
        for attempt in range(1, attempts + 1):
            started = time.monotonic()
            try:
                async with asyncio.timeout(self.settings.translation_timeout(kind)):
                    response = await self.transport.create(response_body(text), kind)
                usage = response.get("usage")
                if not isinstance(usage, dict):
                    usage = {}
                details = usage.get("input_tokens_details")
                diagnostics.event(
                    "provider_usage",
                    model=MODEL,
                    kind=kind,
                    input_tokens=usage.get("input_tokens"),
                    output_tokens=usage.get("output_tokens"),
                    cached_tokens=details.get("cached_tokens")
                    if isinstance(details, dict)
                    else None,
                )
                return validated_response(response)
            except (httpx.TransportError, WebSocketException) as exc:
                error = (
                    TimeoutError()
                    if isinstance(exc, httpx.TimeoutException)
                    else OpenAIUnavailable()
                )
            except (TimeoutError, OpenAIUnavailable, TranslationFailure) as exc:
                error = exc
            fields = diagnostics.error_fields(error)
            diagnostics.event(
                "translation_attempt_failed",
                model=MODEL,
                kind=kind,
                attempt=attempt,
                attempt_ms=max(0, round((time.monotonic() - started) * 1000)),
                **fields,
            )
            if (
                attempt == attempts
                or not _is_transient_error(error)
                or (self.disconnected is not None and self.disconnected.done())
            ):
                raise error from None
            diagnostics.count("retries")
            diagnostics.event(
                "translation_retry",
                model=MODEL,
                kind=kind,
                attempt=attempt + 1,
                **fields,
            )
            await asyncio.sleep(0.2)


@asynccontextmanager
async def openai_translator(
    key: str, mode: str, settings: EndpointSettings
) -> AsyncIterator[OpenAIPairTranslator]:
    headers = {"Authorization": f"Bearer {key}"}
    if mode == "http":
        async with httpx.AsyncClient(
            headers=headers, timeout=None, follow_redirects=False
        ) as client:
            transport = ResponsesHTTP(client)
            try:
                yield OpenAIPairTranslator(transport, settings)
            finally:
                await transport.close()
        return
    async with openai_socket("wss://api.openai.com/v1/responses", key) as socket:
        transport = ResponsesSocket(socket)
        reader = asyncio.create_task(transport.receive())
        try:
            await asyncio.wait_for(transport.warmup(), 15)
            yield OpenAIPairTranslator(transport, settings)
        finally:
            reader.cancel()
            with suppress(
                asyncio.CancelledError, WebSocketException, OpenAIUnavailable
            ):
                await reader
