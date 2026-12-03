from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import secrets
import sys
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path
from urllib.parse import quote, urlparse

from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    Form,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from google import genai
from google.genai import errors
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import Message

from app import admin, diagnostics
from app.endpoint_settings import (
    DEFAULTS,
    EndpointSettings,
    SettingsStore,
    SettingsUnavailable,
    StoredSettingsInvalid,
)
from app.google_audio import (
    MAX_AUDIO_CHUNK_BYTES,
    MAX_FINAL_BACKLOG,
    TRANSCRIBE_MODEL,
    GeminiPairTranslator,
    GoogleAudioSession,
    PairTranslator,
    TranslationBacklogFull,
    TranslationCoordinator,
    live_transcription_config,
    transcript_from_message,
)
from app.openai_audio import openai_audio_session
from app.openai_translation import OpenAIUnavailable, openai_translator

load_dotenv()

logger = logging.getLogger("realtime_translator")
BASE_DIR = Path(__file__).resolve().parent


_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


def _env_bool(name: str, default: bool) -> tuple[bool, bool]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default, True
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True, True
    if normalized in _FALSE_VALUES:
        return False, True
    # Authentication configuration must fail closed on a typo.
    return True, False


def _env_int(name: str, default: int) -> tuple[int, bool]:
    try:
        return int(os.getenv(name, str(default))), True
    except ValueError:
        return default, False


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
CAPTION_PROVIDER = os.getenv("CAPTION_PROVIDER", "google").strip().lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_TRANSLATION_TRANSPORT = (
    os.getenv("OPENAI_TRANSLATION_TRANSPORT", "http").strip().lower()
)
AUTH_ENABLED, _AUTH_ENABLED_VALID = _env_bool("AUTH_ENABLED", True)
APP_PASSWORD = os.getenv("APP_PASSWORD", "").strip()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "").strip()
AUTH_SECRET = os.getenv("AUTH_SECRET", "").strip() or APP_PASSWORD
AUTH_COOKIE_NAME = (
    os.getenv("AUTH_COOKIE_NAME", "translator_auth").strip() or "translator_auth"
)
AUTH_TOKEN_TTL_SECONDS, _AUTH_TOKEN_TTL_VALID = _env_int(
    "AUTH_TOKEN_TTL_SECONDS", 12 * 60 * 60
)
AUTH_COOKIE_SECURE_RAW = os.getenv("AUTH_COOKIE_SECURE")

_PLACEHOLDERS = {
    "change-me",
    "changeme",
    "replace-me",
    "replace-with-a-long-random-value",
    "your-api-key",
    "your-password",
}
_LOGIN_MAX_ATTEMPTS = 5
_LOGIN_WINDOW_SECONDS = 60.0
_LOGIN_TRACKED_IP_CAP = 10_000
_login_attempts: dict[str, deque[float]] = {}
_login_attempts_lock = threading.Lock()

# Google currently limits one live-transcription connection to ten minutes.
# End slightly early so the browser receives a controlled, restartable result.
_SESSION_MAX_SECONDS = 9 * 60 + 45
_GOOGLE_SETUP_TIMEOUT_SECONDS = 15.0
_CONNECTION_CLOSE_TIMEOUT_SECONDS = 2.0
_AUDIO_SEND_TIMEOUT_SECONDS = 2.0
_FINAL_TRANSCRIPT_GRACE_SECONDS = 5.0
_BROWSER_SEND_TIMEOUT_SECONDS = 5.0
_AUDIO_IDLE_SECONDS = 30.0
_AUDIO_BYTES_PER_SECOND = 16_000 * 2
_AUDIO_BURST_BYTES = _AUDIO_BYTES_PER_SECOND * 2
_MAX_QUEUED_AUDIO_FRAMES = 32
_MAX_QUEUED_AUDIO_SECONDS = _MAX_QUEUED_AUDIO_FRAMES * MAX_AUDIO_CHUNK_BYTES / _AUDIO_BYTES_PER_SECOND
_MAX_CONCURRENT_AUDIO_SESSIONS = 4
_audio_session_slots = threading.BoundedSemaphore(_MAX_CONCURRENT_AUDIO_SESSIONS)


def _final_drain_seconds(settings: EndpointSettings) -> float:
    # Allow each accepted final two attempts plus the retry delay.
    return (MAX_FINAL_BACKLOG + 1) * (2 * settings.final_timeout_seconds + 0.25) + 1


def _shutdown_timeout_seconds(settings: EndpointSettings, *, audio: bool = True) -> float:
    windows = 1
    if audio:
        # Translation FIFO, Stop confirmations, and OpenAI items behind a missing predecessor.
        windows = 3 if CAPTION_PROVIDER == "openai" else 2
    return (
        _AUDIO_SEND_TIMEOUT_SECONDS * 2
        + _MAX_QUEUED_AUDIO_SECONDS
        + _FINAL_TRANSCRIPT_GRACE_SECONDS
        + _CONNECTION_CLOSE_TIMEOUT_SECONDS
        + windows * _final_drain_seconds(settings)
        + 5.0
    )


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault(
            "Content-Security-Policy",
            "; ".join(
                (
                    "default-src 'self'",
                    "script-src 'self' 'unsafe-inline'",
                    "style-src 'self' 'unsafe-inline'",
                    "img-src 'self' data:",
                    "connect-src 'self'",
                    "worker-src 'self'",
                    "object-src 'none'",
                    "base-uri 'none'",
                    "frame-ancestors 'none'",
                    "form-action 'self'",
                )
            ),
        )
        response.headers.setdefault("Permissions-Policy", "microphone=(self)")
        # Preserve Origin on native same-origin form POSTs (notably /login).
        # no-referrer makes browsers send Origin: null; same-origin still
        # prevents leaking referrers to other sites.
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cache-Control", "no-store")
        if _request_is_https(request):
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response


def configuration_errors() -> list[str]:
    failures: list[str] = []
    if CAPTION_PROVIDER not in {"google", "openai"}:
        failures.append("caption_provider_invalid")
    elif CAPTION_PROVIDER == "openai":
        if not OPENAI_API_KEY or OPENAI_API_KEY.lower() in _PLACEHOLDERS:
            failures.append("openai_api_key_missing")
        if OPENAI_TRANSLATION_TRANSPORT not in {"http", "websocket"}:
            failures.append("openai_transport_invalid")
    elif not GEMINI_API_KEY or GEMINI_API_KEY.lower() in _PLACEHOLDERS:
        failures.append("gemini_api_key_missing")
    if AUTH_ENABLED:
        if not _AUTH_ENABLED_VALID:
            failures.append("auth_enabled_invalid")
        if not APP_PASSWORD or APP_PASSWORD.lower() in _PLACEHOLDERS:
            failures.append("app_password_missing")
        if not AUTH_SECRET or AUTH_SECRET.lower() in _PLACEHOLDERS:
            failures.append("auth_secret_missing")
        if not _AUTH_TOKEN_TTL_VALID or AUTH_TOKEN_TTL_SECONDS <= 0:
            failures.append("auth_token_ttl_invalid")
        if AUTH_COOKIE_SECURE_RAW and not _valid_optional_bool(AUTH_COOKIE_SECURE_RAW):
            failures.append("auth_cookie_secure_invalid")
    return failures


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    failures = configuration_errors()
    if failures:
        logger.warning("Readiness configuration errors: %s", ", ".join(failures))
    yield


app = FastAPI(
    title="Czech live translation", docs_url=None, redoc_url=None, lifespan=_lifespan
)
app.add_middleware(SecurityHeadersMiddleware)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")
app.state.templates = templates
app.state.endpoint_settings = SettingsStore(
    Path(
        os.getenv("ENDPOINT_SETTINGS_PATH")
        or BASE_DIR.parent / "data" / "endpoint-settings.sqlite3"
    )
)


def _b64url_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    try:
        return base64.b64decode(value + padding, altchars=b"-_", validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("invalid base64url") from exc


def _sign(payload_b64: str) -> str:
    if not AUTH_SECRET:
        return ""
    digest = hmac.new(
        AUTH_SECRET.encode("utf-8"), payload_b64.encode("utf-8"), hashlib.sha256
    ).digest()
    return _b64url_encode(digest)


def create_auth_token() -> str:
    now = int(time.time())
    payload = {"iat": now, "exp": now + AUTH_TOKEN_TTL_SECONDS}
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    return f"{payload_b64}.{_sign(payload_b64)}"


def verify_auth_token(token: str | None) -> bool:
    if not token or not AUTH_SECRET:
        return False
    parts = token.split(".")
    if len(parts) != 2:
        return False
    payload_b64, signature = parts
    expected = _sign(payload_b64)
    if not expected or not secrets.compare_digest(
        expected.encode("ascii"), signature.encode("utf-8")
    ):
        return False
    try:
        payload = json.loads(_b64url_decode(payload_b64))
    except Exception:
        return False
    issued_at = payload.get("iat")
    expires_at = payload.get("exp")
    now = int(time.time())
    return (
        isinstance(issued_at, int)
        and isinstance(expires_at, int)
        and issued_at <= now + 60
        and expires_at >= now
    )


def sanitize_next_path(next_path: str | None) -> str:
    if not next_path or not next_path.startswith("/"):
        return "/"
    if next_path.startswith("//") or "\\" in next_path:
        return "/"
    parsed = urlparse(next_path)
    if parsed.scheme or parsed.netloc:
        return "/"
    return next_path


def is_origin_allowed(origin: str | None, host: str | None) -> bool:
    configured = os.getenv("ALLOWED_ORIGINS", "").strip()
    if configured:
        allowed = {value.strip() for value in configured.split(",") if value.strip()}
        return bool(origin) and origin in allowed
    if not origin or not host:
        return False
    try:
        parsed = urlparse(origin)
        return parsed.scheme in {"http", "https"} and parsed.netloc == host
    except Exception:  # pragma: no cover - urlparse accepts arbitrary strings
        return False


def _request_is_https(request: Request) -> bool:
    # Uvicorn rewrites ASGI scope["scheme"] only for trusted proxy addresses;
    # reading X-Forwarded-Proto here directly would bypass that trust boundary.
    return request.url.scheme == "https"


def _valid_optional_bool(raw: str) -> bool:
    return raw.strip().lower() in (_TRUE_VALUES | _FALSE_VALUES)


def _cookie_secure_for_request(request: Request) -> bool:
    if AUTH_COOKIE_SECURE_RAW is not None and AUTH_COOKIE_SECURE_RAW.strip():
        normalized = AUTH_COOKIE_SECURE_RAW.strip().lower()
        if normalized in _TRUE_VALUES:
            return True
        if normalized in _FALSE_VALUES:
            return False
        return True
    return _request_is_https(request)


def _is_same_origin(request: Request) -> bool:
    source = request.headers.get("origin") or request.headers.get("referer")
    if not source:
        return True
    try:
        return urlparse(source).netloc == request.headers.get("host", "")
    except Exception:  # pragma: no cover - urlparse accepts arbitrary strings
        return False


def _prune_login_attempts(client_ip: str, now: float) -> deque[float] | None:
    attempts = _login_attempts.get(client_ip)
    if attempts is None:
        return None
    cutoff = now - _LOGIN_WINDOW_SECONDS
    while attempts and attempts[0] <= cutoff:
        attempts.popleft()
    if not attempts:
        _login_attempts.pop(client_ip, None)
        return None
    return attempts


def _login_eviction_candidate(now: float) -> str | None:
    """Prefer expired records, then the oldest client below the limit."""
    cutoff = now - _LOGIN_WINDOW_SECONDS
    oldest_unblocked = None
    for client_ip, attempts in _login_attempts.items():
        if attempts[-1] <= cutoff:
            return client_ip
        if oldest_unblocked is None and (
            len(attempts) < _LOGIN_MAX_ATTEMPTS or attempts[0] <= cutoff
        ):
            oldest_unblocked = client_ip
    return oldest_unblocked


def _allow_login_attempt(client_ip: str, *, password_matches: bool) -> bool:
    with _login_attempts_lock:
        now = time.monotonic()
        attempts = _prune_login_attempts(client_ip, now)
        if attempts is not None and len(attempts) >= _LOGIN_MAX_ATTEMPTS:
            return False
        if attempts is None and len(_login_attempts) >= _LOGIN_TRACKED_IP_CAP:
            candidate = _login_eviction_candidate(now)
            if candidate is None:
                return False
            if not password_matches:
                del _login_attempts[candidate]

        if password_matches:
            _login_attempts.pop(client_ip, None)
        else:
            _login_attempts.setdefault(client_ip, deque()).append(now)
        return True


def _admin_enabled() -> bool:
    return (
        bool(ADMIN_PASSWORD)
        and ADMIN_PASSWORD.lower() not in _PLACEHOLDERS
        and not secrets.compare_digest(ADMIN_PASSWORD.encode(), APP_PASSWORD.encode())
    )


def _require_admin(request: Request) -> None:
    if not _admin_enabled():
        raise HTTPException(404)
    challenge = {"WWW-Authenticate": 'Basic realm="Sprava endpointu", charset="UTF-8"'}
    scheme, _, encoded = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "basic" or not encoded:
        raise HTTPException(401, "Přihlaste se jako správce.", headers=challenge)
    try:
        credentials = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        credentials = b""
    username, separator, password = credentials.partition(b":")
    matches = (
        secrets.compare_digest(password, ADMIN_PASSWORD.encode())
        and username == b"admin"
        and bool(separator)
    )
    client_ip = request.client.host if request.client else "unknown"
    if not _allow_login_attempt(f"admin/{client_ip}", password_matches=matches):
        raise HTTPException(429, "Příliš mnoho pokusů o přihlášení.")
    if not matches:
        raise HTTPException(401, "Ověření správce selhalo.", headers=challenge)
    request.state.translator_access = (
        "Přihlášený uživatel" if AUTH_ENABLED else admin.PUBLIC
    )


app.include_router(admin.router, dependencies=[Depends(_require_admin)])


def _render_login(
    request: Request, *, next_path: str = "/", invalid_pwd: bool = False
) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="password_prompt.html",
        context={
            "next_path": sanitize_next_path(next_path),
            "invalid_pwd": invalid_pwd,
        },
        status_code=401 if invalid_pwd else 200,
    )


@app.get("/health")
@app.get("/health/live")
async def health_live() -> dict[str, str]:
    return {"status": "ok"}


async def _readiness(*, allow_admin_repair: bool):
    if configuration_errors():
        return JSONResponse({"status": "not_ready"}, status_code=503)
    try:
        await asyncio.to_thread(app.state.endpoint_settings.load)
    except StoredSettingsInvalid:
        if allow_admin_repair and _admin_enabled():
            return {"status": "admin_repair"}
        return JSONResponse({"status": "not_ready"}, status_code=503)
    except SettingsUnavailable:
        return JSONResponse({"status": "not_ready"}, status_code=503)
    return {"status": "ready"}


@app.get("/health/ready")
async def health_ready():
    return await _readiness(allow_admin_repair=False)


@app.get("/health/routing")
async def health_routing():
    """Keep the proxy route to the authenticated repair form available."""
    return await _readiness(allow_admin_repair=True)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    if AUTH_ENABLED and not verify_auth_token(request.cookies.get(AUTH_COOKIE_NAME)):
        return RedirectResponse(
            url=f"/login?next={quote('/', safe='')}", status_code=303
        )
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "admin_enabled": _admin_enabled(),
            "audio_provider": "OpenAI" if CAPTION_PROVIDER == "openai" else "Google",
        },
    )


@app.get("/login", response_class=HTMLResponse)
async def login_form(request: Request, next: str = "/"):  # noqa: A002
    if not AUTH_ENABLED:
        return RedirectResponse(url="/", status_code=303)
    return _render_login(request, next_path=next)


@app.post("/login")
async def login(
    request: Request,
    password: str = Form(...),
    next_path: str = Form("/", alias="next"),
):
    if not AUTH_ENABLED:
        return RedirectResponse(url="/", status_code=303)
    if not APP_PASSWORD:
        return HTMLResponse("APP_PASSWORD not configured", status_code=500)
    if not _is_same_origin(request):
        raise HTTPException(status_code=403, detail="Cross-origin login not allowed")

    client_ip = request.client.host if request.client else "0.0.0.0"
    password_matches = secrets.compare_digest(
        password.encode("utf-8"), APP_PASSWORD.encode("utf-8")
    )
    if not _allow_login_attempt(client_ip, password_matches=password_matches):
        raise HTTPException(status_code=429, detail="Too many login attempts")

    next_path = sanitize_next_path(next_path)
    if not password_matches:
        return _render_login(request, next_path=next_path, invalid_pwd=True)

    response = RedirectResponse(url=next_path, status_code=303)
    response.set_cookie(
        AUTH_COOKIE_NAME,
        create_auth_token(),
        max_age=AUTH_TOKEN_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=_cookie_secure_for_request(request),
        path="/",
    )
    return response


async def _require_ws_auth(websocket: WebSocket) -> bool:
    if AUTH_ENABLED and not APP_PASSWORD:
        await websocket.close(code=1011, reason="Server not configured")
        return False
    if not is_origin_allowed(
        websocket.headers.get("origin"), websocket.headers.get("host")
    ):
        await websocket.close(code=1008, reason="Origin not allowed")
        return False
    if AUTH_ENABLED and not verify_auth_token(websocket.cookies.get(AUTH_COOKIE_NAME)):
        await websocket.close(code=1008, reason="Unauthorized")
        return False
    return True


class _JsonSender:
    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self._lock = asyncio.Lock()
        self.disconnected: asyncio.Future[int] = asyncio.get_running_loop().create_future()

    def raise_if_disconnected(self) -> None:
        if self.disconnected.done():
            raise WebSocketDisconnect(code=self.disconnected.result())

    async def send(self, payload: dict[str, object]) -> None:
        self.raise_if_disconnected()
        if payload.get("type") == "error":
            code = payload.get("code")
            diagnostics.event("session_error", error_code=code)
            if code not in {
                "translation_failed",
                "interim_translation_failed",
                "session_limit",
            }:
                diagnostics.outcome("terminal_error")
        try:
            async with asyncio.timeout(_BROWSER_SEND_TIMEOUT_SECONDS):
                async with self._lock:
                    self.raise_if_disconnected()
                    await self._websocket.send_json(payload)
        except (TimeoutError, WebSocketDisconnect) as exc:
            if not self.disconnected.done():
                code = exc.code if isinstance(exc, WebSocketDisconnect) else 1006
                self.disconnected.set_result(code)
            raise WebSocketDisconnect(code=self.disconnected.result()) from None
        if payload.get("type") == "ready":
            diagnostics.event("session_ready")
        elif payload.get("type") == "ended":
            diagnostics.outcome("completed")


async def _wait_session_tasks(
    sender: _JsonSender, tasks: set[asyncio.Future]
) -> set[asyncio.Future]:
    # A failed browser write ends the session even if its reader still waits
    # and finalization is blocked on an upstream write or a paid translation.
    done, _ = await asyncio.wait(
        tasks | {sender.disconnected}, return_when=asyncio.FIRST_COMPLETED
    )
    sender.raise_if_disconnected()
    return done


class _ClientProtocolError(RuntimeError):
    def __init__(self, code: int, reason: str, error_code: str) -> None:
        super().__init__(reason)
        self.close_code = code
        self.reason = reason
        self.error_code = error_code


class _ReportedSessionError(RuntimeError):
    """Terminal error already sent to the browser before a bounded drain."""

    def __init__(self, close_code: int, reason: str) -> None:
        super().__init__(reason)
        self.close_code = close_code
        self.reason = reason


class _TranscriptionIncomplete(RuntimeError):
    """The provider did not confirm completion before the finalization deadline."""


class _AudioRateLimiter:
    """Bound paid audio bytes to realtime with a two-second jitter allowance."""

    def __init__(self) -> None:
        self._tokens = float(_AUDIO_BURST_BYTES)
        self._updated_at = time.monotonic()

    def consume(self, size: int) -> bool:
        now = time.monotonic()
        elapsed = max(0.0, now - self._updated_at)
        self._updated_at = now
        self._tokens = min(
            float(_AUDIO_BURST_BYTES),
            self._tokens + (elapsed * _AUDIO_BYTES_PER_SECOND),
        )
        if size > self._tokens:
            return False
        self._tokens -= size
        return True

    async def pace(self, size: int) -> None:
        while not self.consume(size):
            await asyncio.sleep((size - self._tokens) / _AUDIO_BYTES_PER_SECOND)


def _create_google_client() -> genai.Client:
    return genai.Client(api_key=GEMINI_API_KEY)


@asynccontextmanager
async def _connect_google_live(async_client: object, settings: EndpointSettings = DEFAULTS):
    """Bound setup, then leave the established Live session untimed."""

    connection = async_client.live.connect(
        model=TRANSCRIBE_MODEL, config=live_transcription_config()
    )
    google_session = await asyncio.wait_for(
        connection.__aenter__(), timeout=_GOOGLE_SETUP_TIMEOUT_SECONDS
    )
    try:
        yield GoogleAudioSession(google_session, settings)
    finally:
        # Transport teardown must not replace a successful drain or its original error.
        try:
            await asyncio.wait_for(
                connection.__aexit__(*sys.exc_info()), _CONNECTION_CLOSE_TIMEOUT_SECONDS
            )
        except Exception as exc:
            diagnostics.event("upstream_close_failed", **diagnostics.error_fields(exc))


class _AudioInputBuffer:
    """Close admission at Stop and drain every accepted frame before ending input."""

    def __init__(self, session):
        self.session = session
        self.frames: asyncio.Queue[bytes | None] = asyncio.Queue(_MAX_QUEUED_AUDIO_FRAMES + 1)
        self.closed = False
        self.aborted = False
        self.idle = False
        self.drained = asyncio.Event()
        self.failure: Exception | None = None

    def put(self, audio: bytes) -> None:
        if self.frames.qsize() >= _MAX_QUEUED_AUDIO_FRAMES:
            raise _ClientProtocolError(1013, "Audio forwarding backlog", "audio_backpressure")
        self.frames.put_nowait(audio)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.frames.put_nowait(None)  # Reserve one slot for Stop.
        self._release_last_boundary()

    def _release_last_boundary(self) -> None:
        if (
            self.closed
            and self.frames.qsize() == 1
            and isinstance(self.session, GoogleAudioSession)
        ):
            self.session.finish_after_current_frame()

    async def forward(
        self, send_lock: asyncio.Lock, coordinator: TranslationCoordinator | None
    ) -> None:
        limiter = _AudioRateLimiter()
        try:
            while (audio := await self.frames.get()) is not None:
                self._release_last_boundary()
                async with send_lock:
                    await limiter.pace(len(audio))
                    if self.aborted or (
                        coordinator is not None and coordinator.connection_error() is not None
                    ):
                        return
                    if coordinator is not None:
                        coordinator.note_audio()
                    await asyncio.wait_for(
                        self.session.send_audio(audio), _AUDIO_SEND_TIMEOUT_SECONDS
                    )
                    diagnostics.count("audio_bytes", len(audio))
        except Exception as exc:
            self.failure = exc
            raise
        finally:
            self.drained.set()


async def _receive_browser_audio(
    receive: Callable[[], Awaitable[Message]],
    audio_session: object,
    stop_requested: asyncio.Event,
    send_lock: asyncio.Lock,
    coordinator: TranslationCoordinator | None = None,
    buffer: _AudioInputBuffer | None = None,
) -> None:
    """Keep up to 32 frames (3.2 s) while the upstream transport catches up."""
    buffer = buffer or _AudioInputBuffer(audio_session)

    async def read_pcm():
        while True:
            try:
                timeout = (
                    None
                    if buffer.closed or stop_requested.is_set()
                    else _AUDIO_IDLE_SECONDS
                )
                async with asyncio.timeout(timeout):
                    message = await receive()
            except TimeoutError:
                if stop_requested.is_set():
                    continue
                buffer.idle = True
                buffer.close()
                stop_requested.set()
                continue
            if message["type"] == "websocket.disconnect":
                diagnostics.disconnect(message.get("code"))
                return
            if buffer.closed or stop_requested.is_set():
                continue
            audio = message.get("bytes")
            if audio is not None:
                if not audio or len(audio) % 2:
                    raise _ClientProtocolError(
                        1003, "Invalid PCM frame", "invalid_audio"
                    )
                if len(audio) > MAX_AUDIO_CHUNK_BYTES:
                    raise _ClientProtocolError(
                        1009, "Audio frame too large", "audio_too_large"
                    )
                buffer.put(audio)
                continue
            raw = message.get("text")
            try:
                control = (
                    json.loads(raw)
                    if isinstance(raw, str) and len(raw) <= 256
                    else None
                )
            except (ValueError, RecursionError):
                control = None
            if control != {"type": "stop"}:
                raise _ClientProtocolError(
                    1003, "Unsupported client message", "invalid_message"
                )
            diagnostics.stop_requested()
            buffer.close()
            stop_requested.set()

    reader = asyncio.create_task(read_pcm())
    writer = asyncio.create_task(buffer.forward(send_lock, coordinator))
    try:
        done, _ = await asyncio.wait(
            {reader, writer}, return_when=asyncio.FIRST_COMPLETED
        )
        if writer in done:
            writer.result()
        if reader in done:
            reader.result()
            return
        await reader
    finally:
        await _cancel_tasks(reader, writer)


async def _receive_google_transcripts(
    google_session: object,
    coordinator: TranslationCoordinator,
    stop_requested: asyncio.Event,
    provider_limit: asyncio.Event | None = None,
) -> None:
    # AsyncSession.receive() ends after every model turn, so reconnect the
    # iterator while keeping the same Live session open.
    while True:
        received = False
        try:
            async for message in google_session.receive():
                received = True
                if (
                    provider_limit is not None
                    and getattr(message, "go_away", None) is not None
                ):
                    provider_limit.set()
                    stop_requested.set()
                event = transcript_from_message(message)
                if event is not None:
                    kind, text = event
                    # Finals from earlier turns can arrive after Stop. Neither
                    # input_transcription.finished nor turn_complete is a flush
                    # acknowledgement for all audio sent to this connection.
                    if kind == "final" and stop_requested.is_set():
                        coordinator.submit_stopping_final(text)
                    elif not stop_requested.is_set():
                        coordinator.submit(kind, text)
        except errors.APIError as exc:
            # SDK translates a normal WebSocket EOF into APIError(1000).
            if stop_requested.is_set() and _status_code_from_google_error(exc) == 1000:
                return
            raise
        if not received:
            raise RuntimeError("Google Live session ended without a response")


async def _watch_browser_disconnect(websocket: WebSocket) -> None:
    """Replace a failed reader only after it has finished, never concurrently."""
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            diagnostics.disconnect(message.get("code"))
            return


async def _cancel_tasks(*tasks: asyncio.Task[object] | None) -> None:
    selected = [task for task in tasks if task is not None]
    active = [task for task in selected if not task.done()]
    for task in active:
        task.cancel()
    if selected:
        await asyncio.gather(*selected, return_exceptions=True)


async def _close_audio_session(audio_session: object) -> None:
    close = getattr(audio_session, "close", None)
    if callable(close):
        with suppress(Exception):
            await asyncio.wait_for(close(), timeout=_CONNECTION_CLOSE_TIMEOUT_SECONDS)


async def _drain_translations(
    sender: _JsonSender,
    coordinator: TranslationCoordinator,
    translation_task: asyncio.Task[None],
    reported_error: _ReportedSessionError | None,
) -> None:
    # The session deadline covers all admitted finals, including the extra
    # capacity used after audio Stop. An individual translation has its own timeout.
    coordinator.close()
    await translation_task
    if (error := coordinator.connection_error()) is not None:
        if reported_error is None:
            reported_error = await _report_terminal_error(sender, error)
        await coordinator.report_missing_finals()
    if reported_error is not None:
        raise reported_error from None


async def _end_audio_input(audio_session: object, send_lock: asyncio.Lock) -> None:
    # Serialize against an audio frame already in flight when a server-side
    # limit fires. The enclosing timeout includes waiting for that frame.
    async with send_lock:
        await audio_session.end_input()


async def _finish_audio_session(
    sender: _JsonSender,
    audio_session: object,
    upstream_task: asyncio.Task[None],
    coordinator: TranslationCoordinator,
    translation_task: asyncio.Task[None],
    send_lock: asyncio.Lock,
    terminal_error: Exception | None,
    buffer: _AudioInputBuffer,
) -> None:
    # A genuinely empty connection has nothing to flush. Google can keep the
    # live transport open after activity_end, so waiting for EOF here would
    # turn an immediate Start/Stop into a false incomplete-transcription error.
    # note_audio() happens before sending, including sends that stall/fail.
    reported_error = None
    if terminal_error is None and getattr(audio_session, "item_failed", False):
        # Intake stopped on a failed OpenAI turn. Release the browser microphone
        # now while the writer and already committed successors finish normally.
        reported_error = await _report_terminal_error(sender, OpenAIUnavailable())
    elif buffer.idle and terminal_error is None:
        reported_error = await _report_terminal_error(
            sender, _ClientProtocolError(1001, "Audio input stopped", "audio_idle")
        )
    if terminal_error is None:
        try:
            # The queue holds at most 3.2 s of PCM plus one in-flight upstream send.
            await asyncio.wait_for(
                buffer.drained.wait(), _MAX_QUEUED_AUDIO_SECONDS + _AUDIO_SEND_TIMEOUT_SECONDS
            )
        except TimeoutError:
            buffer.aborted = True
            terminal_error = _TranscriptionIncomplete()
    connection_error = coordinator.connection_error()
    terminal_error = terminal_error or connection_error
    if buffer.failure is not None:
        terminal_error = terminal_error or _TranscriptionIncomplete()
    # A failed write can leave earlier audio on a still-readable upstream.
    # Report the unconfirmed tail and give accepted speech its normal Stop grace.
    await_transcripts = coordinator.has_input and connection_error is None and (
        terminal_error is None or buffer.failure is not None
        or isinstance(terminal_error, _TranscriptionIncomplete)
    )
    if terminal_error is None and coordinator.has_input:
        try:
            await asyncio.wait_for(
                _end_audio_input(audio_session, send_lock),
                timeout=_AUDIO_SEND_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            terminal_error = exc
    if await_transcripts:
        if terminal_error is not None and reported_error is None:
            reported_error = await _report_terminal_error(sender, terminal_error)
        try:
            # OpenAI confirms all items. Google requires a clean EOF across all turns.
            watched = {upstream_task}
            if coordinator.disconnected is not None:
                watched.add(coordinator.disconnected)
            done, _ = await asyncio.wait(
                watched,
                timeout=_FINAL_TRANSCRIPT_GRACE_SECONDS,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if upstream_task in done:
                upstream_task.result()
            elif (error := coordinator.connection_error()) is not None:
                raise error
            else:
                raise _TranscriptionIncomplete()
        except Exception as exc:
            terminal_error = terminal_error or exc

    await _cancel_tasks(upstream_task)
    if isinstance(terminal_error, (_TranscriptionIncomplete, TranslationBacklogFull)) and getattr(
        audio_session, "item_failed", False
    ):
        # An ordered transcription failure preceded the missing or blocked successor.
        terminal_error = OpenAIUnavailable()
    drain_confirmed = getattr(audio_session, "drain_confirmed_finals", None)
    confirmed_tail = ()
    if terminal_error is not None and drain_confirmed is not None:
        confirmed_tail = tuple(drain_confirmed())
    if confirmed_tail:
        coordinator.clear_interim()
        coordinator.accept_confirmed_tail(confirmed_tail)
    coordinator.stop_previews()
    if reported_error is None and terminal_error is not None:
        reported_error = await _report_terminal_error(sender, terminal_error)
    await _close_audio_session(audio_session)
    await _drain_translations(sender, coordinator, translation_task, reported_error)


@asynccontextmanager
async def _session_providers(settings: EndpointSettings, *, audio: bool):
    async with AsyncExitStack() as stack:
        if CAPTION_PROVIDER == "openai":
            translator = await stack.enter_async_context(
                openai_translator(
                    OPENAI_API_KEY, OPENAI_TRANSLATION_TRANSPORT, settings
                )
            )
            connection = (
                openai_audio_session(OPENAI_API_KEY, settings) if audio else None
            )
        else:
            client = _create_google_client().aio

            async def close_client() -> None:
                with suppress(Exception):
                    await asyncio.wait_for(
                        client.aclose(), timeout=_CONNECTION_CLOSE_TIMEOUT_SECONDS
                    )

            stack.push_async_callback(close_client)
            translator = GeminiPairTranslator(client, settings)
            connection = _connect_google_live(client, settings) if audio else None
        session = (
            await stack.enter_async_context(connection)
            if connection is not None
            else None
        )
        yield translator, session


async def _receive_openai_transcripts(
    session, coordinator: TranslationCoordinator, stop_requested: asyncio.Event
) -> None:
    failed = False
    async for kind, text in session.transcripts():
        if kind == "failed":
            # A failed predecessor is a gap, not a reason to lose later committed items.
            failed = True
            stop_requested.set()
            await coordinator.withdraw()
        elif kind == "interim" and not text:
            await coordinator.withdraw()
        elif kind == "final" and stop_requested.is_set():
            coordinator.submit_stopping_final(text)
        elif not stop_requested.is_set():
            coordinator.submit(kind, text)
    if failed:
        raise OpenAIUnavailable()


async def _run_audio_session(
    websocket: WebSocket,
    sender: _JsonSender,
    settings: EndpointSettings,
    translator: PairTranslator,
    audio_session: object,
    receive: Callable[[], Awaitable[Message]],
) -> bool:
    coordinator = TranslationCoordinator(
        translator, sender.send, report=sender.send, settings=settings
    )
    browser_task: asyncio.Task[None] | None = None
    upstream_task: asyncio.Task[None] | None = None
    translation_task: asyncio.Task[None] | None = None
    limit_task: asyncio.Task[None] | None = None
    stop_task: asyncio.Task[bool] | None = None
    finish_task: asyncio.Task[None] | None = None

    try:
        stop_requested = asyncio.Event()
        send_lock = asyncio.Lock()
        provider_limit = asyncio.Event()
        buffer = _AudioInputBuffer(audio_session)

        async def wait_limit() -> None:
            with suppress(TimeoutError):
                await asyncio.wait_for(provider_limit.wait(), _SESSION_MAX_SECONDS)

        translation_task = asyncio.create_task(coordinator.run())
        if CAPTION_PROVIDER == "openai":
            receive_upstream = _receive_openai_transcripts(
                audio_session, coordinator, stop_requested
            )
        else:
            receive_upstream = _receive_google_transcripts(
                audio_session, coordinator, stop_requested, provider_limit
            )
        upstream_task = asyncio.create_task(receive_upstream)
        browser_task = asyncio.create_task(
            _receive_browser_audio(
                receive, audio_session, stop_requested, send_lock, coordinator, buffer
            )
        )
        limit_task = asyncio.create_task(wait_limit())
        stop_task = asyncio.create_task(stop_requested.wait())

        await sender.send({"type": "ready"})
        watched = {browser_task, upstream_task, translation_task, limit_task, stop_task}
        if coordinator.disconnected is not None:
            watched.add(coordinator.disconnected)
        done = await _wait_session_tasks(sender, watched)

        terminal_error = coordinator.connection_error()
        if browser_task in done:
            try:
                browser_task.result()
            except WebSocketDisconnect:
                raise
            except Exception as exc:
                if exc is buffer.failure and (stop_requested.is_set() or limit_task in done):
                    terminal_error = terminal_error or _TranscriptionIncomplete()
                else:
                    terminal_error = terminal_error or exc
                # The original reader has finished. This is now the sole
                # reader, including throughout finalization and drain.
                browser_task = asyncio.create_task(_watch_browser_disconnect(websocket))
            else:
                # Cancel paid work BEFORE the connection context tries to
                # close its transport (that close can itself take seconds).
                coordinator.close()
                await _cancel_tasks(
                    upstream_task, translation_task, limit_task, stop_task
                )
                return False

        if translation_task in done:
            translation_task.result()
            raise RuntimeError("translation actor ended unexpectedly")
        if upstream_task in done:
            try:
                upstream_task.result()
            except Exception as exc:
                terminal_error = terminal_error or exc
            else:
                if not stop_requested.is_set():
                    terminal_error = terminal_error or RuntimeError(
                        "Transcription session ended unexpectedly"
                    )

        stop_requested.set()
        buffer.aborted = terminal_error is not None
        buffer.close()
        if limit_task in done or provider_limit.is_set():
            await sender.send(
                {"type": "error", "code": "session_limit", "recoverable": True}
            )
        await _cancel_tasks(limit_task, stop_task)
        finish_task = asyncio.create_task(
            asyncio.wait_for(
                _finish_audio_session(
                    sender,
                    audio_session,
                    upstream_task,
                    coordinator,
                    translation_task,
                    send_lock,
                    terminal_error,
                    buffer,
                ),
                timeout=_shutdown_timeout_seconds(settings),
            )
        )
        done = await _wait_session_tasks(
            sender, {finish_task, browser_task, translation_task}
        )
        if browser_task in done:
            try:
                browser_task.result()
            except WebSocketDisconnect:
                raise
            except Exception:
                # A send to a closing provider is not a browser disconnect. Keep the
                # accepted final translations and observe the real browser during drain.
                browser_task = asyncio.create_task(_watch_browser_disconnect(websocket))
                done = await _wait_session_tasks(
                    sender, {browser_task, finish_task, translation_task}
                )
                if browser_task in done:
                    return False
            else:
                return False
        if translation_task in done and not translation_task.cancelled():
            # Propagate failed browser writes immediately. The shutdown deadline
            # cancels the worker itself and reports its timeout through finish_task.
            translation_task.result()
        await finish_task
        return True
    finally:
        coordinator.close()
        await _cancel_tasks(
            browser_task,
            upstream_task,
            translation_task,
            limit_task,
            stop_task,
            finish_task,
        )


async def _receive_browser_transcripts(
    receive: Callable[[], Awaitable[Message]],
    sender: _JsonSender,
    coordinator: TranslationCoordinator,
    stop_requested: asyncio.Event,
) -> None:
    """One reader, including during final drain. No audio or provider options."""
    # Bound message frequency separately from the actor's paid-request throttle.
    tokens = 40.0
    updated_at = time.monotonic()
    while True:
        message = await receive()
        if message["type"] == "websocket.disconnect":
            diagnostics.disconnect(message.get("code"))
            return
        if stop_requested.is_set():
            continue
        raw = message.get("text")
        if not isinstance(raw, str):
            raise _ClientProtocolError(1008, "Text required", "invalid_message")
        # One Unicode character can occupy two six-character JSON escapes.
        if len(raw) > coordinator.settings.max_transcript_chars * 12 + 128:
            raise _ClientProtocolError(
                1009, "Transcript too large", "transcript_too_large"
            )
        try:
            payload = json.loads(raw)
        except (ValueError, RecursionError):
            payload = None
        if payload == {"type": "stop"}:
            diagnostics.stop_requested()
            stop_requested.set()
            continue
        now = time.monotonic()
        tokens = min(40.0, tokens + max(0, now - updated_at) * 20)
        updated_at = now
        if tokens < 1:
            raise _ClientProtocolError(
                1008, "Transcript rate exceeded", "transcript_rate_exceeded"
            )
        tokens -= 1
        if (
            not isinstance(payload, dict)
            or set(payload) != {"type", "text"}
            or payload["type"] not in ("interim", "final")
            or not isinstance(payload["text"], str)
        ):
            raise _ClientProtocolError(1008, "Invalid transcript", "invalid_message")
        text = payload["text"]
        if len(text) > coordinator.settings.max_transcript_chars:
            raise _ClientProtocolError(
                1009, "Transcript too large", "transcript_too_large"
            )
        if not text.strip():
            if payload["type"] == "final":
                raise _ClientProtocolError(1008, "Empty final", "invalid_message")
            await coordinator.withdraw()
        else:
            coordinator.submit(payload["type"], text)


async def _finish_transcript_session(
    sender: _JsonSender,
    coordinator: TranslationCoordinator,
    translation_task: asyncio.Task[None],
    terminal_error: Exception | None,
    limit_reached: bool,
) -> None:
    coordinator.close()
    if limit_reached:
        await sender.send(
            {"type": "error", "code": "session_limit", "recoverable": True}
        )
    reported = (
        await _report_terminal_error(sender, terminal_error)
        if terminal_error is not None
        else None
    )
    await _drain_translations(sender, coordinator, translation_task, reported)


async def _run_transcript_session(
    websocket: WebSocket,
    sender: _JsonSender,
    coordinator: TranslationCoordinator,
    receive: Callable[[], Awaitable[Message]],
) -> bool:
    settings = coordinator.settings
    stop_requested = asyncio.Event()
    translation_task = asyncio.create_task(coordinator.run())
    browser_task = asyncio.create_task(
        _receive_browser_transcripts(receive, sender, coordinator, stop_requested)
    )
    limit_task = asyncio.create_task(asyncio.sleep(_SESSION_MAX_SECONDS))
    stop_task = asyncio.create_task(stop_requested.wait())
    finish_task = None
    try:
        await sender.send({"type": "ready"})
        watched = {browser_task, translation_task, limit_task, stop_task}
        if coordinator.disconnected is not None:
            watched.add(coordinator.disconnected)
        done = await _wait_session_tasks(sender, watched)
        terminal_error = coordinator.connection_error()
        if browser_task in done:
            try:
                browser_task.result()
            except WebSocketDisconnect:
                raise
            except Exception as exc:
                terminal_error = exc
                browser_task = asyncio.create_task(_watch_browser_disconnect(websocket))
            else:
                return False
        if translation_task in done:
            translation_task.result()
            raise RuntimeError("Translation actor ended unexpectedly")
        stop_requested.set()
        coordinator.close()
        await _cancel_tasks(limit_task, stop_task)
        finish_task = asyncio.create_task(
            asyncio.wait_for(
                _finish_transcript_session(
                    sender,
                    coordinator,
                    translation_task,
                    terminal_error,
                    limit_task in done,
                ),
                timeout=_shutdown_timeout_seconds(settings, audio=False),
            )
        )
        done = await _wait_session_tasks(sender, {browser_task, finish_task})
        if browser_task in done:
            browser_task.result()
            return False
        finish_task.result()
        return True
    finally:
        coordinator.close()
        await _cancel_tasks(
            browser_task, translation_task, limit_task, stop_task, finish_task
        )


async def _serve_session(websocket: WebSocket, sender: _JsonSender) -> bool:
    audio = websocket.url.path == "/ws/audio"
    first_read = asyncio.create_task(websocket.receive())
    pending_read: asyncio.Task[Message] | None = first_read
    setup_finished = False

    async def receive() -> Message:
        # Hand off the same read to the session, including any input already received.
        nonlocal pending_read
        if pending_read is not None:
            read, pending_read = pending_read, None
            return await read
        return await websocket.receive()

    async def serve() -> bool:
        nonlocal setup_finished
        settings, _ = await asyncio.to_thread(websocket.app.state.endpoint_settings.load)
        async with _session_providers(settings, audio=audio) as (translator, speech):
            setup_finished = True
            if audio:
                return await _run_audio_session(
                    websocket, sender, settings, translator, speech, receive
                )
            coordinator = TranslationCoordinator(
                translator, sender.send, report=sender.send, settings=settings
            )
            return await _run_transcript_session(websocket, sender, coordinator, receive)

    session_task = asyncio.create_task(serve())
    try:
        # The browser can close while the provider handshake is still in flight.
        done, _ = await asyncio.wait(
            {first_read, session_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if first_read in done and not setup_finished:
            message = first_read.result()
            if message["type"] == "websocket.disconnect":
                diagnostics.disconnect(message.get("code"))
                return False
        return await session_task
    finally:
        await _cancel_tasks(first_read, session_task)


def _status_code_from_google_error(exc: BaseException) -> int | None:
    value = getattr(exc, "code", None)
    if isinstance(value, int):
        return value
    value = getattr(exc, "status_code", None)
    return value if isinstance(value, int) else None


async def _best_effort_error(
    sender: _JsonSender, code: str, *, recoverable: bool = False
) -> None:
    with suppress(Exception):
        await sender.send({"type": "error", "code": code, "recoverable": recoverable})
    sender.raise_if_disconnected()


async def _report_terminal_error(
    sender: _JsonSender, exc: BaseException
) -> _ReportedSessionError:
    """Tell the UI to release its microphone before final translations drain."""

    if isinstance(exc, (asyncio.CancelledError, WebSocketDisconnect)):
        raise exc
    if isinstance(exc, _ClientProtocolError):
        code = exc.error_code
        recoverable = code in {"audio_idle", "audio_backpressure"}
        close_code = exc.close_code
        reason = exc.reason
    elif isinstance(exc, TranslationBacklogFull):
        code = "translation_backlog_full"
        recoverable = False
        close_code = 1013
        reason = "Try again later"
    elif isinstance(exc, _TranscriptionIncomplete):
        code = "transcription_incomplete"
        recoverable = True
        close_code = 1011
        reason = "Transcription completion unconfirmed"
    elif isinstance(exc, OpenAIUnavailable):
        limited = exc.status_code == 429
        code = "openai_rate_limited" if limited else "openai_unavailable"
        close_code = 1013 if limited else 1011
        reason = "OpenAI unavailable"
        recoverable = True
    elif isinstance(exc, errors.APIError):
        status = _status_code_from_google_error(exc)
        if status == 429:
            code = "google_rate_limited"
            close_code = 1013
            reason = "Google rate limited"
        else:
            logger.warning("Google API session failed (status=%s)", status)
            code = "google_unavailable"
            close_code = 1011
            reason = "Google unavailable"
        recoverable = True
    elif isinstance(exc, asyncio.TimeoutError):
        code = "openai_timeout" if CAPTION_PROVIDER == "openai" else "google_timeout"
        recoverable = True
        close_code = 1011
        reason = "Upstream timeout"
    else:
        # SDK exception messages and chained tracebacks can contain raw server
        # responses, including transcripts. Log only the exception's class.
        logger.error("Audio translation session failed (type=%s)", type(exc).__name__)
        code = "session_failed"
        recoverable = True
        close_code = 1011
        reason = "Session failed"

    diagnostics.event(
        "session_exception", error_code=code, **diagnostics.error_fields(exc)
    )
    await _best_effort_error(sender, code, recoverable=recoverable)
    return _ReportedSessionError(close_code, reason)


async def _best_effort_close(websocket: WebSocket, code: int, reason: str) -> None:
    diagnostics.event("session_close_requested", close_code=code)
    with suppress(Exception):
        await asyncio.wait_for(
            websocket.close(code=code, reason=reason), _CONNECTION_CLOSE_TIMEOUT_SECONDS
        )


@app.websocket("/ws/transcript")
@app.websocket("/ws/audio")
async def audio_websocket(websocket: WebSocket):
    stt = (
        "web_speech"
        if websocket.url.path == "/ws/transcript"
        else f"{CAPTION_PROVIDER}_audio"
    )
    with diagnostics.session(stt):
        try:
            await _handle_audio_websocket(websocket)
        except WebSocketDisconnect as exc:
            diagnostics.disconnect(exc.code)


async def _handle_audio_websocket(websocket: WebSocket):
    if not await _require_ws_auth(websocket):
        diagnostics.outcome("auth_rejected")
        diagnostics.event("session_close_requested", close_code=1008)
        return
    if configuration_errors():
        diagnostics.outcome("not_configured")
        diagnostics.event("session_close_requested", close_code=1011)
        await websocket.close(code=1011, reason="Server not configured")
        return

    slot_acquired = _audio_session_slots.acquire(blocking=False)
    if not slot_acquired:
        await websocket.accept()
        sender = _JsonSender(websocket)
        await _best_effort_error(sender, "server_busy", recoverable=True)
        await _best_effort_close(websocket, 1013, "Server busy")
        diagnostics.outcome("server_busy")
        return
    completed = False
    try:
        # accept() is inside the slot's finally scope: an aborted handshake must
        # not permanently consume one of the fixed paid-session slots.
        await websocket.accept()
        sender = _JsonSender(websocket)
        try:
            completed = await _serve_session(websocket, sender)
        except WebSocketDisconnect:
            raise
        except _ReportedSessionError as exc:
            # Its JSON error was sent before the possibly long final drain.
            await _best_effort_close(websocket, exc.close_code, exc.reason)
        except _ClientProtocolError as exc:
            await _best_effort_error(sender, exc.error_code)
            await _best_effort_close(websocket, exc.close_code, exc.reason)
        except SettingsUnavailable:
            await _best_effort_error(sender, "settings_unavailable", recoverable=True)
            await _best_effort_close(websocket, 1013, "Endpoint settings unavailable")
        except TranslationBacklogFull:
            await _best_effort_error(sender, "translation_backlog_full")
            await _best_effort_close(websocket, 1013, "Try again later")
        except OpenAIUnavailable as exc:
            reported = await _report_terminal_error(sender, exc)
            await _best_effort_close(websocket, reported.close_code, reported.reason)
        except errors.APIError as exc:
            diagnostics.event("upstream_error", **diagnostics.error_fields(exc))
            status = _status_code_from_google_error(exc)
            if status == 429:
                await _best_effort_error(
                    sender, "google_rate_limited", recoverable=True
                )
                await _best_effort_close(websocket, 1013, "Google rate limited")
            else:
                logger.warning("Google API session failed (status=%s)", status)
                await _best_effort_error(sender, "google_unavailable", recoverable=True)
                await _best_effort_close(websocket, 1011, "Google unavailable")
        except asyncio.TimeoutError as exc:
            diagnostics.event("upstream_error", **diagnostics.error_fields(exc))
            code = (
                "openai_timeout" if CAPTION_PROVIDER == "openai" else "google_timeout"
            )
            await _best_effort_error(sender, code, recoverable=True)
            await _best_effort_close(websocket, 1011, "Upstream timeout")
        except Exception as exc:
            diagnostics.event("session_exception", **diagnostics.error_fields(exc))
            logger.error(
                "Audio translation session failed (type=%s)", type(exc).__name__
            )
            await _best_effort_error(sender, "session_failed", recoverable=True)
            await _best_effort_close(websocket, 1011, "Session failed")
    finally:
        _audio_session_slots.release()
    if completed:
        # A browser starts its fallback immediately on close. Release the paid slot first.
        with suppress(WebSocketDisconnect):
            await sender.send({"type": "ended"})
            await _best_effort_close(websocket, 1000, "Finished")
