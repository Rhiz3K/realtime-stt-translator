from dataclasses import asdict
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient
from starlette.routing import Mount, WebSocketRoute

from app import main
from app.endpoint_settings import DEFAULTS, SettingsStore

ORIGIN = {"origin": "http://testserver"}
CREDENTIALS = ("admin", "admin-only-test-password")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "ADMIN_PASSWORD", CREDENTIALS[1])
    monkeypatch.setattr(main, "APP_PASSWORD", "translator-test-password")
    monkeypatch.setattr(main, "AUTH_SECRET", "test-signing-secret")
    monkeypatch.setattr(main, "GEMINI_API_KEY", "test-private-provider-key")
    main._login_attempts.clear()
    with TestClient(main.app) as client:
        yield client
    main._login_attempts.clear()


class Page(HTMLParser):
    """Read the links and form values a browser actually receives."""

    def __init__(self, response):
        super().__init__()
        self.links = {}
        self.inputs = {}
        self.feed(response.text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and "aria-label" in attrs:
            self.links[attrs["aria-label"]] = attrs["href"]
        if tag == "input" and "name" in attrs:
            self.inputs[attrs["name"]] = attrs


def form_for(client, key):
    response = client.get(f"/admin/endpoints/{key}", auth=CREDENTIALS)
    assert response.status_code == 200
    return {key: attrs["value"] for key, attrs in Page(response).inputs.items()}


@pytest.mark.parametrize("auth_enabled", [True, False])
def test_admin_requires_its_own_credentials_for_every_route(
    client, monkeypatch, auth_enabled
):
    monkeypatch.setattr(main, "AUTH_ENABLED", auth_enabled)
    client.cookies.set(main.AUTH_COOKIE_NAME, main.create_auth_token())
    for method, path in [
        ("GET", "/admin"),
        ("GET", "/admin/endpoints/audio"),
        ("POST", "/admin/endpoints/audio"),
    ]:
        response = client.request(method, path)
        assert response.status_code == 401
        assert response.headers["www-authenticate"].startswith("Basic ")
        assert (
            client.request(method, path, auth=("admin", main.APP_PASSWORD)).status_code
            == 401
        )
    assert client.get("/admin", auth=CREDENTIALS).status_code == 200
    assert (
        main.GEMINI_API_KEY
        not in client.get("/admin/endpoints/audio", auth=CREDENTIALS).text
    )


@pytest.mark.parametrize("password", ["", "change-me", "translator-test-password"])
def test_unconfigured_admin_is_closed_without_affecting_translator(
    client, monkeypatch, password
):
    monkeypatch.setattr(main, "ADMIN_PASSWORD", password)
    monkeypatch.setattr(main, "AUTH_ENABLED", False)
    assert client.get("/admin", auth=CREDENTIALS).status_code == 404
    home = client.get("/")
    assert home.status_code == 200 and 'href="/admin/"' not in home.text


def test_overview_links_to_http_and_websocket_details(client):
    client.cookies.set(main.AUTH_COOKIE_NAME, main.create_auth_token())
    assert 'href="/admin/"' in client.get("/").text
    overview = client.get("/admin", auth=CREDENTIALS)
    links = Page(overview).links
    registered = set()
    for route in main.app.routes:
        if isinstance(route, Mount):
            registered.add(f"Detail GET {route.path}/{{path}}")
        elif isinstance(route, WebSocketRoute):
            registered.add(f"Detail WS {route.path}")
        else:
            registered.update(
                f"Detail {method} {route.path}" for method in route.methods - {"HEAD"}
            )
    assert set(links) == registered
    for path in links.values():
        assert client.get(path, auth=CREDENTIALS).status_code == 200
    ready = client.get(links["Detail GET /health/ready"], auth=CREDENTIALS)
    assert "HTTP 503" in ready.text and "pouze pro čtení" in ready.text
    assert Page(ready).inputs == {}
    assert (
        client.post(
            links["Detail GET /health/ready"], auth=CREDENTIALS, headers=ORIGIN
        ).status_code
        == 405
    )
    audio = client.get(links["Detail WS /ws/audio"], auth=CREDENTIALS)
    assert "PCM16" in audio.text and "16 kHz" in audio.text
    assert "Společné pro" in audio.text and "Výchozí" in audio.text
    assert Page(audio).inputs["segment_target_seconds"]["min"] == "0.1"


@pytest.mark.parametrize(
    ("changes", "invalid_field"),
    [
        (
            {"segment_min_seconds": "8", "segment_target_seconds": "6"},
            "segment_min_seconds",
        ),
        (
            {"segment_target_seconds": "15", "segment_max_seconds": "12"},
            "segment_max_seconds",
        ),
        ({"segment_min_seconds": "0"}, "segment_min_seconds"),
        ({"interim_timeout_seconds": "nan"}, "interim_timeout_seconds"),
        ({"final_timeout_seconds": "999"}, "final_timeout_seconds"),
    ],
)
def test_invalid_audio_fields_are_identified_and_save_nothing(
    client, settings_store, changes, invalid_field
):
    path = "/admin/endpoints/audio"
    valid = form_for(client, "audio") | {"final_timeout_seconds": "17"}
    assert (
        client.post(
            path, auth=CREDENTIALS, data=valid, headers=ORIGIN, follow_redirects=False
        ).status_code
        == 303
    )
    before = settings_store.load()
    fields = form_for(client, "audio") | {"final_timeout_seconds": "23"} | changes
    invalid = client.post(path, data=fields, auth=CREDENTIALS, headers=ORIGIN)
    assert invalid.status_code == 422
    field = Page(invalid).inputs[invalid_field]
    assert (
        field["aria-invalid"] == "true"
        and f"error-{invalid_field}" in field["aria-describedby"]
    )
    assert 'role="alert"' in invalid.text
    assert SettingsStore(settings_store.path).load() == before


def test_save_persists_and_stale_or_cross_origin_forms_cannot_overwrite(
    client, settings_store, monkeypatch
):
    text = form_for(client, "transcript")
    stale_audio = form_for(client, "audio")
    text.update(max_transcript_chars="50", final_timeout_seconds="19")
    path = "/admin/endpoints/transcript"
    assert client.post(path, data=text, auth=CREDENTIALS).status_code == 403
    assert (
        client.post(
            path,
            data=text,
            auth=CREDENTIALS,
            headers={"origin": "https://other.example"},
        ).status_code
        == 403
    )
    assert settings_store.load() == (DEFAULTS, 0)
    response = client.post(path, data=text, auth=CREDENTIALS, headers=ORIGIN)
    assert response.status_code == 200 and "Nastavení bylo uloženo" in response.text
    # Recreate the store and app lifespan to verify the next process sees the same settings.
    new_store = SettingsStore(settings_store.path)
    monkeypatch.setattr(main.app.state, "endpoint_settings", new_store)
    with TestClient(main.app) as restarted:
        audio = form_for(restarted, "audio")
        assert float(audio["final_timeout_seconds"]) == 19
        assert "max_transcript_chars" not in audio
        stale_audio["segment_max_seconds"] = "20"
        conflict = restarted.post(
            "/admin/endpoints/audio", data=stale_audio, auth=CREDENTIALS, headers=ORIGIN
        )
        assert conflict.status_code == 409
        assert float(Page(conflict).inputs["final_timeout_seconds"]["value"]) == 19
        assert new_store.load()[1] == 1
        audio["segment_max_seconds"] = "20"
        assert (
            restarted.post(
                "/admin/endpoints/audio", data=audio, auth=CREDENTIALS, headers=ORIGIN
            ).status_code
            == 200
        )
    saved, version = new_store.load()
    assert version == 2
    assert asdict(saved) == asdict(DEFAULTS) | {
        "max_transcript_chars": 50,
        "final_timeout_seconds": 19,
        "segment_max_seconds": 20,
    }
