"""Administrator views for the application's HTTP and WebSocket endpoints."""

from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool

from app.endpoint_settings import (
    DEFAULTS,
    OPTIONS,
    SEGMENT_LENGTHS,
    SHARED_TIMEOUTS,
    InvalidSettings,
    SettingsConflict,
    SettingsUnavailable,
)


@dataclass(frozen=True, slots=True)
class Endpoint:
    method: str
    path: str
    summary: str
    access: str
    detail: str
    options: tuple[str, ...] = ()


PUBLIC = "Veřejný přístup"
ADMIN = "Pouze správce"
ENDPOINTS = {
    "transcript": Endpoint(
        "WS",
        "/ws/transcript",
        "Překlad českého přepisu",
        "translator",
        "Přijímá průběžné a finální texty z Web Speech a vrací anglický a ruský překlad.",
        ("max_transcript_chars", *SHARED_TIMEOUTS),
    ),
    "audio": Endpoint(
        "WS",
        "/ws/audio",
        "Přepis a překlad zvuku",
        "translator",
        "Přijímá mono PCM16 little-endian, 16 kHz. Plný rámec trvá 100 ms a má 3 200 bajtů. Slouží jako zvuková záloha Web Speech.",
        (*SEGMENT_LENGTHS, *SHARED_TIMEOUTS),
    ),
    "home": Endpoint(
        "GET",
        "/",
        "Živý překlad",
        "translator",
        "Zobrazí překladač. Při zapnutém přihlášení přesměruje návštěvníka bez platné relace na přihlášení (HTTP 303).",
    ),
    "login-form": Endpoint(
        "GET",
        "/login",
        "Přihlašovací formulář",
        PUBLIC,
        "Zobrazí formulář pro vstup do překladače. Při vypnutém přihlášení přesměruje na úvodní stránku.",
    ),
    "login": Endpoint(
        "POST",
        "/login",
        "Přihlášení do překladače",
        PUBLIC,
        "Po ověření hesla nastaví přihlašovací cookie a přesměruje uživatele (HTTP 303). Chybné heslo vrací HTTP 401, překročení limitu pokusů HTTP 429.",
    ),
    "health": Endpoint(
        "GET",
        "/health",
        "Kontrola běhu procesu",
        PUBLIC,
        "Alias pro /health/live. Běžící proces vrací HTTP 200.",
    ),
    "live": Endpoint(
        "GET",
        "/health/live",
        "Kontrola běhu procesu",
        PUBLIC,
        "Běžící proces vrací HTTP 200 se stavem ok.",
    ),
    "ready": Endpoint(
        "GET",
        "/health/ready",
        "Připravenost k provozu",
        PUBLIC,
        "Kontroluje konfiguraci Gemini a přihlášení. Vrací HTTP 200 (ready) nebo HTTP 503 (not_ready). Používá ji i kontrola kontejneru.",
    ),
    "schema": Endpoint(
        "GET",
        "/openapi.json",
        "Schéma HTTP API",
        PUBLIC,
        "Vrací popis veřejného HTTP rozhraní ve formátu OpenAPI. Podporuje i metodu HEAD.",
    ),
    "static": Endpoint(
        "GET",
        "/static/{path}",
        "Statické soubory",
        PUBLIC,
        "Poskytuje styly a skripty aplikace. Podporuje i metodu HEAD.",
    ),
    "admin": Endpoint(
        "GET",
        "/admin/",
        "Přehled endpointů",
        ADMIN,
        "Zobrazí seznam endpointů a odkazy na jejich detail.",
    ),
    "endpoint-detail": Endpoint(
        "GET",
        "/admin/endpoints/{key}",
        "Detail endpointu",
        ADMIN,
        "Zobrazí vlastnosti endpointu a platné hodnoty jeho nastavení.",
    ),
    "endpoint-save": Endpoint(
        "POST",
        "/admin/endpoints/{key}",
        "Uložení nastavení",
        ADMIN,
        "Ověří změny a uloží je pro nové relace. Neplatné údaje vrací HTTP 422 a zastaralý formulář HTTP 409.",
    ),
}


router = APIRouter(prefix="/admin", include_in_schema=False)


def _endpoint(key: str) -> Endpoint:
    if key not in ENDPOINTS:
        raise HTTPException(404, "Endpoint nebyl nalezen.")
    return ENDPOINTS[key]


@router.get("/", response_class=HTMLResponse)
def index(request: Request):
    return request.app.state.templates.TemplateResponse(
        request, "admin_endpoints.html", {"endpoints": ENDPOINTS}
    )


def _detail(
    request: Request,
    key: str,
    *,
    submitted: dict[str, str] | None = None,
    submitted_revision: int | None = None,
    errors: dict[str, str] | None = None,
    notice: str = "",
    status: int = 200,
) -> HTMLResponse:
    endpoint = _endpoint(key)
    try:
        current, revision = (
            request.app.state.endpoint_settings.load()
            if endpoint.options
            else (DEFAULTS, 0)
        )
    except SettingsUnavailable:
        raise HTTPException(503, "Uložená nastavení jsou dočasně nedostupná.") from None
    return request.app.state.templates.TemplateResponse(
        request,
        "admin_endpoint.html",
        {
            "endpoint": endpoint,
            "key": key,
            "options": OPTIONS,
            "shared": SHARED_TIMEOUTS,
            "current": asdict(current),
            "defaults": asdict(DEFAULTS),
            "revision": revision if submitted_revision is None else submitted_revision,
            "submitted": submitted or {},
            "errors": errors or {},
            "notice": notice,
        },
        status_code=status,
    )


@router.get("/endpoints/{key}", response_class=HTMLResponse)
def detail(request: Request, key: str, saved: bool = False):
    return _detail(request, key, notice="Nastavení bylo uloženo." if saved else "")


@router.post("/endpoints/{key}", response_class=HTMLResponse)
async def save(request: Request, key: str):
    endpoint = _endpoint(key)
    if not endpoint.options:
        raise HTTPException(
            405, "Tento endpoint je pouze pro čtení.", headers={"Allow": "GET"}
        )
    # Native same-origin form submissions carry Origin or Referer, including behind a trusted proxy.
    source = request.headers.get("origin") or request.headers.get("referer") or ""
    try:
        same_origin = urlsplit(source)[:2] == urlsplit(str(request.url))[:2]
    except ValueError:
        same_origin = False
    if not same_origin:
        raise HTTPException(403, "Neplatný původ požadavku.")

    async with request.form(max_files=0) as form:
        submitted = {name: form.get(name, "") for name in endpoint.options}
        try:
            revision = int(form.get("revision", ""))
        except (ValueError, TypeError):
            raise HTTPException(400, "Chybí platná verze formuláře.") from None
    try:
        await run_in_threadpool(
            request.app.state.endpoint_settings.save, submitted, revision
        )
    except InvalidSettings as exc:
        return await run_in_threadpool(
            _detail,
            request,
            key,
            submitted=submitted,
            submitted_revision=revision,
            errors=exc.errors,
            status=422,
        )
    except SettingsConflict:
        return await run_in_threadpool(
            _detail,
            request,
            key,
            notice="Nastavení se mezitím změnilo. Zkontrolujte aktuální hodnoty a uložte je znovu.",
            status=409,
        )
    except SettingsUnavailable:
        raise HTTPException(503, "Nastavení se nepodařilo uložit.") from None
    return RedirectResponse(f"/admin/endpoints/{key}?saved=true", status_code=303)
