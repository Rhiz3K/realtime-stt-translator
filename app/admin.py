"""Administrator views for the application's HTTP and WebSocket endpoints."""

import json
import logging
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
    StoredSettings,
)

logger = logging.getLogger("realtime_translator.admin")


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
        "Kontroluje konfiguraci zvoleného poskytovatele, přihlášení a uložená nastavení endpointů. Vrací HTTP 200 (ready) nebo HTTP 503 (not_ready).",
    ),
    "routing": Endpoint(
        "GET",
        "/health/routing",
        "Dostupnost aplikace pro směrování",
        PUBLIC,
        "Docker a Coolify tímto endpointem ověřují, že aplikace může obsloužit překlad nebo zpřístupnit správci opravu hodnot nastavení. V ostatních případech vrací HTTP 503.",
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
        "Zobrazí vlastnosti endpointu a uložené hodnoty jeho nastavení. Neplatné uložené hodnoty označí k opravě. Nedostupné nebo poškozené úložiště vrací HTTP 503.",
    ),
    "endpoint-save": Endpoint(
        "POST",
        "/admin/endpoints/{key}",
        "Uložení nastavení",
        ADMIN,
        "Ověří změny a uloží je pro nové relace. Neplatné údaje vrací HTTP 422, zastaralý formulář HTTP 409, požadavek z jiného původu HTTP 403 a nedostupné úložiště HTTP 503.",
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


def _stored_text(value: object) -> str:
    """A bounded rendering of a stored value that failed validation."""
    # ASCII escapes keep any stored text encodable, including a lone surrogate.
    text = json.dumps(value)
    return text if len(text) <= 40 else f"{text[:39]}…"


def _repair_notice(endpoint: Endpoint, stored: StoredSettings) -> str:
    if stored.undecodable:
        return (
            "Uložený záznam nastavení nelze přečíst, proto server odmítá nové relace. "
            "Formulář nabízí výchozí hodnoty. Uložením záznam nahradíte a výchozí hodnoty "
            "se použijí i pro nastavení mimo tento formulář."
        )
    if not stored.errors:
        return ""
    notice = (
        "Uložená nastavení obsahují neplatné hodnoty, proto server odmítá nové relace."
    )
    here = stored.errors.keys() & set(endpoint.options)
    if here:
        notice += " Opravte označená pole a formulář uložte."
    # A form changes only its own options, so the rest waits for the endpoint that shows it.
    elsewhere = [
        other.path
        for other in ENDPOINTS.values()
        if (stored.errors.keys() - here) & set(other.options)
    ]
    if elsewhere:
        notice += f" {'Další neplatné' if here else 'Neplatné'} hodnoty opravte v detailu {', '.join(elsewhere)}."
    return notice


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
    current, revision, stored_errors = asdict(DEFAULTS), 0, {}
    if endpoint.options:
        try:
            stored = request.app.state.endpoint_settings.inspect()
        except SettingsUnavailable:
            raise HTTPException(
                503,
                "Uložená nastavení nelze načíst. Úložiště je nedostupné nebo poškozené a aplikace ho sama nepřepíše.",
            ) from None
        revision = stored.revision
        # A stored value that failed validation is shown as stored, so it is clear what to correct.
        current = {
            name: _stored_text(value) if name in stored.errors else value
            for name, value in stored.values.items()
        }
        stored_errors = {
            name: f"Uložená hodnota je neplatná. {message}"
            for name, message in stored.errors.items()
        }
        notice = " ".join(filter(None, (notice, _repair_notice(endpoint, stored))))
    return request.app.state.templates.TemplateResponse(
        request,
        "admin_endpoint.html",
        {
            "endpoint": endpoint,
            "key": key,
            "options": OPTIONS,
            "shared": SHARED_TIMEOUTS,
            "current": current,
            "defaults": asdict(DEFAULTS),
            "revision": revision if submitted_revision is None else submitted_revision,
            "submitted": submitted or {},
            # A submitted form is judged by what the administrator typed, not by what was stored.
            "errors": stored_errors if errors is None else errors,
            "notice": notice,
        },
        status_code=status,
    )


def _require_same_origin(request: Request) -> None:
    """Refuse a save the browser did not send from this exact origin, and say what differed."""
    # Native same-origin form submissions carry Origin or Referer, including behind a trusted proxy.
    source = request.headers.get("origin") or request.headers.get("referer") or ""
    try:
        sent, seen = urlsplit(source)[:2], urlsplit(str(request.url))[:2]
    except ValueError:
        sent = seen = ("", "")
    if all(sent) and sent == seen:
        return
    reason = "origin_missing"
    advice = (
        "Požadavek nenese ověřitelnou hlavičku Origin ani Referer, takže nelze potvrdit, "
        "že formulář odeslala administrace."
    )
    if all(sent) and all(seen):
        reason = "host_mismatch"
        advice = f"Formulář přišel z {'://'.join(sent)}, server ale požadavek vidí jako {'://'.join(seen)}."
        if sent[1] != seen[1]:
            advice += (
                " Pokud jste jej odeslali z administrace, reverzní proxy nepředává původní hlavičku Host."
                " Nastavte ji tak, aby Host zachovala."
            )
        else:
            # Only the proxy that ends HTTPS knows the browser's scheme. Its header is read here
            # to explain the refusal, never to decide it: that trust is FORWARDED_ALLOW_IPS alone.
            forwarded = [
                value.strip() for value in request.headers.getlist("x-forwarded-proto")
            ]
            peer = request.client.host if request.client else ""
            if forwarded == [sent[0]] and peer:
                reason = "untrusted_proxy"
                advice += (
                    f" Hlavička X-Forwarded-Proto: {sent[0]} dorazila, server ji ale od adresy {peer} nepřijímá."
                    " Je-li to adresa vaší proxy, přidejte ji nebo její síť do FORWARDED_ALLOW_IPS"
                    " a aplikaci restartujte."
                )
            else:
                reason = "scheme_mismatch"
                advice += (
                    " Schéma se server dozvídá jen z hlavičky X-Forwarded-Proto od důvěryhodné proxy."
                    f" Ověřte, že ji proxy posílá právě jednou s hodnotou {sent[0]} a že je adresa proxy"
                    " uvedena ve FORWARDED_ALLOW_IPS; potom aplikaci restartujte."
                )
    # The reason is one of four fixed words: no header, address or setting reaches the log.
    logger.warning("Admin settings save rejected: %s", reason)
    raise HTTPException(
        403, f"Neplatný původ požadavku. {advice} Nastavení zůstalo beze změny."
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
    _require_same_origin(request)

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
        raise HTTPException(
            503,
            "Nastavení se nepodařilo uložit. Úložiště je nedostupné nebo poškozené a aplikace ho sama nepřepíše.",
        ) from None
    return RedirectResponse(f"/admin/endpoints/{key}?saved=true", status_code=303)
