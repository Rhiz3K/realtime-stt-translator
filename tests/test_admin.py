import json
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from html.parser import HTMLParser

import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from starlette.routing import Mount, WebSocketRoute
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from app import admin, main
from app.endpoint_settings import (
    DEFAULTS,
    SettingsConflict,
    SettingsStore,
    SettingsUnavailable,
    StoredSettingsInvalid,
)

ORIGIN = {"origin": "http://testserver"}
CREDENTIALS = ("admin", "admin-only-test-password")
SAVED = "Nastavení bylo uloženo."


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
    """Read the links, form values and messages a browser actually receives."""

    def __init__(self, response):
        super().__init__()
        self.links = {}
        self.inputs = {}
        self.notice = ""
        self.errors = {}
        self._message = None
        self.feed(response.text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and "aria-label" in attrs:
            self.links[attrs["aria-label"]] = attrs["href"]
        if tag == "input" and "name" in attrs:
            self.inputs[attrs["name"]] = attrs
        if tag == "p" and attrs.get("class") == "admin-notice":
            self._message = "notice"
        if tag == "p" and attrs.get("class") == "field-error":
            self._message = attrs["id"].removeprefix("error-")
            self.errors[self._message] = ""

    def handle_data(self, data):
        if self._message == "notice":
            self.notice += data
        elif self._message:
            self.errors[self._message] += data

    def handle_endtag(self, tag):
        if tag == "p":
            self._message = None

    @property
    def form(self):
        return {name: attrs["value"] for name, attrs in self.inputs.items()}


def form_for(client, key):
    response = client.get(f"/admin/endpoints/{key}", auth=CREDENTIALS)
    assert response.status_code == 200
    return Page(response).form


def stored_row(store):
    """The row as SQLite holds it, whether or not the application accepts it."""
    with closing(sqlite3.connect(store.path)) as db:
        return db.execute(
            "SELECT revision, values_json FROM endpoint_settings"
        ).fetchone()


def test_repairable_row_keeps_only_the_admin_route_available(client, settings_store, monkeypatch):
    settings_store.save({"max_transcript_chars": "100"}, 0)
    overwrite_record(settings_store, {"max_transcript_chars": -2})
    assert client.get("/health/ready").status_code == 503
    assert client.get("/health/routing").json() == {"status": "admin_repair"}
    with monkeypatch.context() as patch:
        patch.setattr(main, "ADMIN_PASSWORD", "")
        assert client.get("/health/routing").status_code == 503
    form = form_for(client, "transcript")
    form["max_transcript_chars"] = "100"
    saved = client.post("/admin/endpoints/transcript", data=form, auth=CREDENTIALS, headers=ORIGIN)
    assert saved.status_code == 200
    assert client.get("/health/ready").json() == {"status": "ready"}
    assert client.get("/health/routing").json() == {"status": "ready"}


def overwrite_record(store, record):
    """Replace the saved JSON as a manual edit or an older release would, keeping the revision."""
    text = record if isinstance(record, str) else json.dumps(record)
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE endpoint_settings SET values_json = ?", (text,))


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


def test_absent_store_serves_defaults_and_reading_creates_nothing(
    client, settings_store
):
    directory = settings_store.path.parent
    assert settings_store.load() == (DEFAULTS, 0)
    page = Page(client.get("/admin/endpoints/audio", auth=CREDENTIALS))
    assert page.notice == "" and page.errors == {}
    assert page.form["revision"] == "0"
    assert float(page.form["segment_max_seconds"]) == DEFAULTS.segment_max_seconds
    assert not directory.exists()

    # Even a file that vanishes after it was found must not be created by a read.
    directory.mkdir()
    with pytest.raises(SettingsUnavailable), settings_store._connection():
        pass
    assert list(directory.iterdir()) == []

    # An empty file is an empty database. Reading it must not write a schema into it.
    settings_store.path.write_bytes(b"")
    assert settings_store.load() == (DEFAULTS, 0)
    assert form_for(client, "audio")["revision"] == "0"
    assert settings_store.path.read_bytes() == b""
    assert list(directory.iterdir()) == [settings_store.path]

    settings_store.save({"final_timeout_seconds": "19"}, 0)
    assert settings_store.load() == (replace(DEFAULTS, final_timeout_seconds=19.0), 1)


def test_reading_needs_no_write_access_and_a_refused_write_changes_nothing(
    client, settings_store
):
    settings_store.save({"final_timeout_seconds": "19"}, 0)
    directory = settings_store.path.parent
    before = settings_store.path.read_bytes()
    settings_store.path.chmod(0o444)
    directory.chmod(0o555)
    try:
        if os.access(directory, os.W_OK):
            pytest.skip("this account ignores file permissions")
        assert settings_store.load()[0].final_timeout_seconds == 19
        form = form_for(client, "audio")
        assert float(form["final_timeout_seconds"]) == 19
        refused = client.post(
            "/admin/endpoints/audio",
            data=form | {"final_timeout_seconds": "20"},
            auth=CREDENTIALS,
            headers=ORIGIN,
        )
        assert refused.status_code == 503
    finally:
        directory.chmod(0o755)
        settings_store.path.chmod(0o644)
    assert settings_store.path.read_bytes() == before
    assert list(directory.iterdir()) == [settings_store.path]


def _not_a_database(store):
    store.path.parent.mkdir()
    store.path.write_bytes(b"not a database")


def _truncated(store):
    # SQLite reads the cut-off page as an empty table, so only an integrity check notices.
    store.save({"final_timeout_seconds": "19"}, 0)
    data = store.path.read_bytes()
    store.path.write_bytes(data[: len(data) - 1000])


def _foreign_schema(store):
    store.path.parent.mkdir()
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("CREATE TABLE endpoint_settings (id INTEGER PRIMARY KEY, body TEXT)")
        db.execute("INSERT INTO endpoint_settings VALUES (1, '{}')")


def _revision_without_a_number(store):
    store.save({}, 0)
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE endpoint_settings SET revision = 'latest'")


@pytest.mark.parametrize(
    "damage",
    [_not_a_database, _truncated, _foreign_schema, _revision_without_a_number],
)
def test_damaged_store_stays_unavailable_and_is_never_rewritten(
    client, settings_store, damage
):
    damage(settings_store)
    before = settings_store.path.read_bytes()
    for use in (
        settings_store.load,
        settings_store.inspect,
        lambda: settings_store.save({"final_timeout_seconds": "20"}, 0),
    ):
        with pytest.raises(SettingsUnavailable) as failure:
            use()
        # Not the repairable kind: no form may offer to replace a damaged file.
        assert type(failure.value) is SettingsUnavailable

    path = "/admin/endpoints/audio"
    assert client.get(path, auth=CREDENTIALS).status_code == 503
    form = {name: str(value) for name, value in asdict(DEFAULTS).items()}
    for revision in ("0", "1"):
        refused = client.post(
            path, data=form | {"revision": revision}, auth=CREDENTIALS, headers=ORIGIN
        )
        assert refused.status_code == 503
    # Pages that do not read settings stay available to the administrator.
    assert client.get("/admin", auth=CREDENTIALS).status_code == 200
    assert client.get("/admin/endpoints/ready", auth=CREDENTIALS).status_code == 200

    assert settings_store.path.read_bytes() == before
    assert list(settings_store.path.parent.iterdir()) == [settings_store.path]


def test_invalid_stored_value_is_shown_with_its_revision_and_repaired_by_a_save(
    client, settings_store
):
    settings_store.save(
        {"max_transcript_chars": "50", "segment_target_seconds": "5"}, 0
    )
    settings_store.save({"interim_timeout_seconds": "7"}, 1)
    record = json.loads(stored_row(settings_store)[1]) | {"final_timeout_seconds": 999}
    overwrite_record(settings_store, record)

    # Sessions stay refused, and the failure names the option without its value.
    with pytest.raises(SettingsUnavailable) as refused:
        settings_store.load()
    assert type(refused.value) is StoredSettingsInvalid
    assert refused.value.fields == ("final_timeout_seconds",)
    assert "999" not in str(refused.value)

    path = "/admin/endpoints/audio"
    response = client.get(path, auth=CREDENTIALS)
    page = Page(response)
    assert response.status_code == 200
    assert "neplatné hodnoty" in page.notice and "/ws/transcript" not in page.notice
    assert page.form["revision"] == "2"
    assert page.form["final_timeout_seconds"] == "999"
    assert page.inputs["final_timeout_seconds"]["aria-invalid"] == "true"
    assert list(page.errors) == ["final_timeout_seconds"]
    assert page.errors["final_timeout_seconds"].startswith(
        "Uložená hodnota je neplatná."
    )
    # Opening the form repairs nothing by itself.
    assert stored_row(settings_store) == (2, json.dumps(record))

    # Sending the stored value back is judged like any other input and keeps the form's revision.
    rejected = client.post(path, data=page.form, auth=CREDENTIALS, headers=ORIGIN)
    again = Page(rejected)
    assert rejected.status_code == 422 and again.form["revision"] == "2"
    assert again.errors == {"final_timeout_seconds": "Zadejte číslo v rozsahu 1 až 60."}
    assert "neplatné hodnoty" in again.notice
    # A corrected field is no longer marked when a different field stops the save.
    rejected = client.post(
        path,
        data=page.form | {"final_timeout_seconds": "20", "segment_min_seconds": "8"},
        auth=CREDENTIALS,
        headers=ORIGIN,
    )
    again = Page(rejected)
    assert rejected.status_code == 422
    assert set(again.errors) == {"segment_min_seconds", "segment_target_seconds"}
    assert again.form["final_timeout_seconds"] == "20"
    assert stored_row(settings_store) == (2, json.dumps(record))

    repaired = client.post(
        path,
        data=page.form | {"final_timeout_seconds": "20"},
        auth=CREDENTIALS,
        headers=ORIGIN,
    )
    assert repaired.status_code == 200 and Page(repaired).notice == SAVED
    saved, revision = settings_store.load()
    assert revision == 3
    # The transcript limit belongs to the other endpoint and survives the repair.
    assert asdict(saved) == asdict(DEFAULTS) | {
        "max_transcript_chars": 50,
        "segment_target_seconds": 5,
        "interim_timeout_seconds": 7,
        "final_timeout_seconds": 20,
    }


def test_repair_can_keep_a_numeric_string_while_correcting_a_related_setting(client, settings_store):
    settings_store.save({"segment_target_seconds": "6"}, 0)
    record = json.loads(stored_row(settings_store)[1]) | {"segment_min_seconds": "10"}
    overwrite_record(settings_store, record)
    path = "/admin/endpoints/audio"
    page = Page(client.get(path, auth=CREDENTIALS))
    assert float(page.form["segment_min_seconds"]) == 10
    assert set(page.errors) == {"segment_min_seconds", "segment_target_seconds"}
    response = client.post(
        path, data=page.form | {"segment_target_seconds": "11"}, auth=CREDENTIALS, headers=ORIGIN
    )
    assert response.status_code == 200
    assert settings_store.load()[0].segment_min_seconds == 10


def test_repair_changes_only_the_options_of_its_own_form(client, settings_store):
    settings_store.save({"segment_min_seconds": "1"}, 0)
    record = json.loads(stored_row(settings_store)[1]) | {
        "max_transcript_chars": 99999,
        "segment_max_seconds": "\ud800<script>" + "x" * 5000,
    }
    overwrite_record(settings_store, record)

    response = client.get("/admin/endpoints/audio", auth=CREDENTIALS)
    audio = Page(response)
    assert list(audio.errors) == ["segment_max_seconds"]
    assert "/ws/transcript" in audio.notice
    # Whatever the row holds is shown escaped and shortened, even text UTF-8 cannot carry.
    assert "<script>x" not in response.text and "x" * 40 not in response.text
    assert audio.form["segment_max_seconds"].startswith('"\\ud800<script>xxx')
    saved = client.post(
        "/admin/endpoints/audio",
        data=audio.form | {"segment_max_seconds": "20"},
        auth=CREDENTIALS,
        headers=ORIGIN,
    )
    after = Page(saved)
    assert saved.status_code == 200 and after.errors == {}
    assert after.notice.startswith(SAVED) and "/ws/transcript" in after.notice
    # The transcript limit was not on that form: it is neither reset nor replaced by a default.
    revision, text = stored_row(settings_store)
    assert revision == 2
    assert json.loads(text) == record | {"segment_max_seconds": 20}
    with pytest.raises(StoredSettingsInvalid) as refused:
        settings_store.load()
    assert refused.value.fields == ("max_transcript_chars",)

    transcript = Page(client.get("/admin/endpoints/transcript", auth=CREDENTIALS))
    assert list(transcript.errors) == ["max_transcript_chars"]
    assert "/ws/audio" not in transcript.notice
    assert transcript.form["revision"] == "2"
    assert transcript.form["max_transcript_chars"] == "99999"
    done = client.post(
        "/admin/endpoints/transcript",
        data=transcript.form | {"max_transcript_chars": "9000"},
        auth=CREDENTIALS,
        headers=ORIGIN,
    )
    assert Page(done).notice == SAVED
    assert settings_store.load() == (
        replace(
            DEFAULTS,
            max_transcript_chars=9000,
            segment_min_seconds=1.0,
            segment_max_seconds=20.0,
        ),
        3,
    )


@pytest.mark.parametrize("record", ["{cut off", "[1, 2]"])
def test_undecodable_record_is_replaced_only_by_an_explicit_save(
    client, settings_store, record
):
    settings_store.save({"max_transcript_chars": "50"}, 0)
    overwrite_record(settings_store, record)
    with pytest.raises(StoredSettingsInvalid) as refused:
        settings_store.load()
    assert refused.value.fields == ()

    path = "/admin/endpoints/transcript"
    page = Page(client.get(path, auth=CREDENTIALS))
    assert "nelze přečíst" in page.notice and page.errors == {}
    assert page.form["revision"] == "1"
    assert int(page.form["max_transcript_chars"]) == DEFAULTS.max_transcript_chars
    assert stored_row(settings_store) == (1, record)

    saved = client.post(
        path,
        data=page.form | {"max_transcript_chars": "70"},
        auth=CREDENTIALS,
        headers=ORIGIN,
    )
    assert Page(saved).notice == SAVED
    assert settings_store.load() == (replace(DEFAULTS, max_transcript_chars=70), 2)


def test_two_forms_repairing_the_same_revision_cannot_both_win(client, settings_store):
    settings_store.save({}, 0)
    overwrite_record(settings_store, asdict(DEFAULTS) | {"final_timeout_seconds": 999})
    first, second = form_for(client, "audio"), form_for(client, "transcript")
    assert first["revision"] == second["revision"] == "1"
    won = client.post(
        "/admin/endpoints/audio",
        data=first | {"final_timeout_seconds": "20"},
        auth=CREDENTIALS,
        headers=ORIGIN,
        follow_redirects=False,
    )
    assert won.status_code == 303
    lost = client.post(
        "/admin/endpoints/transcript",
        data=second | {"final_timeout_seconds": "30"},
        auth=CREDENTIALS,
        headers=ORIGIN,
    )
    page = Page(lost)
    assert lost.status_code == 409
    assert "mezitím změnilo" in page.notice and "neplatné" not in page.notice
    # The losing form is redrawn from the winner's repair and its revision.
    assert page.form["revision"] == "2" and page.errors == {}
    assert float(page.form["final_timeout_seconds"]) == 20
    assert settings_store.load() == (replace(DEFAULTS, final_timeout_seconds=20.0), 2)


def test_simultaneous_saves_of_one_revision_store_exactly_one(settings_store):
    settings_store.save({}, 0)
    overwrite_record(settings_store, asdict(DEFAULTS) | {"final_timeout_seconds": 999})
    candidates = [str(seconds) for seconds in range(20, 28)]
    start = threading.Barrier(len(candidates))

    def repair(seconds):
        start.wait()
        try:
            settings_store.save({"final_timeout_seconds": seconds}, 1)
        except SettingsConflict:
            return None
        return float(seconds)

    with ThreadPoolExecutor(len(candidates)) as pool:
        winners = [value for value in pool.map(repair, candidates) if value is not None]
    assert len(winners) == 1
    assert settings_store.load() == (
        replace(DEFAULTS, final_timeout_seconds=winners[0]),
        2,
    )


def test_https_origin_is_refused_with_a_remedy_until_the_proxy_is_trusted(
    client, settings_store, caplog
):
    path = "/admin/endpoints/transcript"
    form = form_for(client, "transcript") | {"max_transcript_chars": "50"}
    behind_proxy = {"origin": "https://testserver", "x-forwarded-proto": "https"}

    def refusal(headers):
        response = client.post(path, data=form, auth=CREDENTIALS, headers=headers)
        assert response.status_code == 403
        return response.json()["detail"]

    # The proxy ended HTTPS, but this server was not told to believe its header.
    untrusted = refusal(behind_proxy)
    assert "https://testserver" in untrusted and "http://testserver" in untrusted
    assert "FORWARDED_ALLOW_IPS" in untrusted and "testclient" in untrusted
    assert "X-Forwarded-Proto" in refusal({"origin": "https://testserver"})
    assert "Host" in refusal({"origin": "https://other.example"})
    assert "Host" in refusal({"referer": "https://other.example/admin/"})
    assert "Origin" in refusal({})
    # An opaque Origin is never rescued by a Referer.
    assert "Origin" in refusal(
        {"origin": "null", "referer": f"http://testserver{path}"}
    )
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == "realtime_translator.admin"
    ] == [
        f"Admin settings save rejected: {reason}"
        for reason in (
            "untrusted_proxy",
            "scheme_mismatch",
            "host_mismatch",
            "host_mismatch",
            "origin_missing",
            "origin_missing",
        )
    ]
    assert not settings_store.path.exists()

    # Trusting the proxy is the whole remedy: the same request is now same-origin.
    trusted = TestClient(ProxyHeadersMiddleware(main.app, trusted_hosts=["testclient"]))
    accepted = trusted.post(
        path, data=form, auth=CREDENTIALS, headers=behind_proxy, follow_redirects=False
    )
    assert accepted.status_code == 303
    assert settings_store.load() == (replace(DEFAULTS, max_transcript_chars=50), 1)
    # The check is as strict as before: a plain HTTP page no longer matches what the server sees.
    downgraded = trusted.post(
        path,
        data=form_for(client, "transcript"),
        auth=CREDENTIALS,
        headers=ORIGIN | {"x-forwarded-proto": "https"},
    )
    assert downgraded.status_code == 403
    assert settings_store.load()[1] == 1


def test_same_origin_referer_alone_still_authorizes_a_save(client, settings_store):
    path = "/admin/endpoints/transcript"
    form = form_for(client, "transcript") | {"max_transcript_chars": "50"}
    saved = client.post(
        path,
        data=form,
        auth=CREDENTIALS,
        headers={"referer": f"http://testserver{path}"},
    )
    assert saved.status_code == 200 and Page(saved).notice == SAVED
    assert settings_store.load()[0].max_transcript_chars == 50


def test_request_without_any_address_is_not_its_own_origin():
    # Over a Unix socket a client may send no Host: neither side of the comparison has an address.
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "server": None,
            "path": "/admin/endpoints/audio",
            "query_string": b"",
            "headers": [],
        }
    )
    with pytest.raises(HTTPException) as refused:
        admin._require_same_origin(request)
    assert refused.value.status_code == 403
