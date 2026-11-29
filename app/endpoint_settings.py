"""Server-owned endpoint settings, snapshotted once for each WebSocket session."""

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class EndpointSettings:
    max_transcript_chars: int = 12_000
    interim_timeout_seconds: float = 6.0
    final_timeout_seconds: float = 15.0
    segment_min_seconds: float = 2.0
    segment_target_seconds: float = 6.0
    segment_max_seconds: float = 12.0

    def translation_timeout(self, kind: str) -> float:
        return (
            self.final_timeout_seconds
            if kind == "final"
            else self.interim_timeout_seconds
        )


DEFAULTS = EndpointSettings()


@dataclass(frozen=True, slots=True)
class Option:
    label: str
    description: str
    unit: str
    minimum: float
    maximum: float


OPTIONS = {
    "max_transcript_chars": Option(
        "Maximální délka přepisu",
        "Nejdelší text, který server přijme v jedné zprávě.",
        "znaků",
        1,
        DEFAULTS.max_transcript_chars,
    ),
    "interim_timeout_seconds": Option(
        "Časový limit průběžného překladu",
        "Jak dlouho server čeká na překlad rozpracované věty.",
        "s",
        1,
        30,
    ),
    "final_timeout_seconds": Option(
        "Časový limit finálního překladu",
        "Jak dlouho může trvat jeden pokus o překlad uzavřené věty.",
        "s",
        1,
        60,
    ),
    "segment_min_seconds": Option(
        "Minimální délka úseku",
        "Od této délky může pauza v řeči ukončit úsek.",
        "s",
        0.1,
        30,
    ),
    "segment_target_seconds": Option(
        "Cílová délka úseku",
        "Od této délky stačí k ukončení úseku kratší pauza.",
        "s",
        0.1,
        30,
    ),
    "segment_max_seconds": Option(
        "Maximální délka úseku",
        "Po této době server ukončí úsek i při souvislé řeči.",
        "s",
        0.1,
        30,
    ),
}

SHARED_TIMEOUTS = ("interim_timeout_seconds", "final_timeout_seconds")
SEGMENT_LENGTHS = (
    "segment_min_seconds",
    "segment_target_seconds",
    "segment_max_seconds",
)


class InvalidSettings(ValueError):
    def __init__(self, errors: dict[str, str]):
        super().__init__("Invalid endpoint settings")
        self.errors = errors


class SettingsConflict(Exception):
    """The form was opened against an older revision."""


class SettingsUnavailable(Exception):
    """No session may start: storage is inaccessible, damaged, or holds values that fail validation."""


class StoredSettingsInvalid(SettingsUnavailable):
    """Storage is readable, but an administrator has to repair the saved values first."""

    def __init__(self, fields: tuple[str, ...]):
        super().__init__("Stored endpoint settings are invalid")
        # Option names only, never values. Empty when the whole record is undecodable.
        self.fields = fields


@dataclass(frozen=True, slots=True)
class StoredSettings:
    """The saved row as an administrator sees it, including values no session may use."""

    # Validated numbers. A name listed in `errors` keeps the stored value exactly as it is.
    values: dict[str, object]
    revision: int
    errors: dict[str, str]
    # The record is not a JSON object, so `values` are the defaults.
    undecodable: bool = False

    @property
    def valid(self) -> bool:
        return not self.errors and not self.undecodable


def _check(raw: dict) -> tuple[dict[str, int | float], dict[str, str]]:
    """Convert every option that can be converted and explain each one no session may use."""
    values = {}
    errors = {}
    for key, option in OPTIONS.items():
        try:
            convert = int if isinstance(getattr(DEFAULTS, key), int) else float
            value = convert(str(raw[key]))
            if not option.minimum <= value <= option.maximum:
                raise ValueError
            values[key] = value
        except (KeyError, ValueError, OverflowError):
            number_type = (
                "celé číslo" if isinstance(getattr(DEFAULTS, key), int) else "číslo"
            )
            errors[key] = (
                f"Zadejte {number_type} v rozsahu {option.minimum} až {option.maximum}."
            )
    low, target, high = SEGMENT_LENGTHS
    if low in values and target in values and values[low] > values[target]:
        errors[low] = "Minimum musí být menší nebo rovno cílové délce."
        errors[target] = "Cílová délka musí být větší nebo rovna minimu."
    if target in values and high in values and values[target] > values[high]:
        errors[high] = "Maximum musí být větší nebo rovno cílové délce."
        errors[target] = "Cílová délka musí být mezi minimem a maximem."
    return values, errors


class SettingsStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connection(self, *, create: bool = False):
        try:
            if create:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                db = sqlite3.connect(self.path, timeout=3)
            else:
                # mode=rw opens only an existing file, so reading never creates the store.
                uri = f"{self.path.absolute().as_uri()}?mode=rw"
                db = sqlite3.connect(uri, uri=True, timeout=3)
            with closing(db), db:
                # A truncated file can read like an empty table, which a save would then overwrite.
                if db.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
                    raise SettingsUnavailable
                if create:
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS endpoint_settings "
                        "(id INTEGER PRIMARY KEY CHECK (id = 1), revision INTEGER NOT NULL, values_json TEXT NOT NULL)"
                    )
                yield db
        except (OSError, sqlite3.Error) as exc:
            raise SettingsUnavailable from exc

    @staticmethod
    def _read(db: sqlite3.Connection) -> StoredSettings:
        row = None
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'endpoint_settings'"
        ).fetchone():
            row = db.execute(
                "SELECT values_json, revision FROM endpoint_settings WHERE id = 1"
            ).fetchone()
        if row is None:
            return StoredSettings(asdict(DEFAULTS), 0, {})
        values_json, revision = row
        if type(revision) is not int:
            # Without a usable revision no form could be checked against this row.
            raise SettingsUnavailable
        try:
            raw = asdict(DEFAULTS) | json.loads(values_json)
        except (TypeError, ValueError, RecursionError):
            return StoredSettings(asdict(DEFAULTS), revision, {}, undecodable=True)
        values, errors = _check(raw)
        return StoredSettings(
            {key: raw[key] if key in errors else values[key] for key in OPTIONS},
            revision,
            errors,
        )

    def inspect(self) -> StoredSettings:
        """The saved row for an administrator. Reading never creates or changes the store."""
        # Existing deployments can use defaults on a read-only filesystem until the first edit.
        try:
            self.path.stat()
        except FileNotFoundError:
            return StoredSettings(asdict(DEFAULTS), 0, {})
        except OSError as exc:
            raise SettingsUnavailable from exc
        with self._connection() as db:
            return self._read(db)

    def load(self) -> tuple[EndpointSettings, int]:
        """Settings for a new session. Fails closed while the saved values need a repair."""
        stored = self.inspect()
        if not stored.valid:
            raise StoredSettingsInvalid(tuple(stored.errors))
        return EndpointSettings(**stored.values), stored.revision

    def save(self, values: dict[str, str], revision: int) -> None:
        """Store one form; options it does not carry keep their stored value, valid or not."""
        with self._connection(create=True) as db:
            db.execute("BEGIN IMMEDIATE")
            stored = self._read(db)
            if revision != stored.revision:
                raise SettingsConflict
            merged = stored.values | values
            checked, errors = _check(merged)
            # Options outside this form may await their own repair; a submitted one must be valid.
            if errors.keys() & values.keys():
                raise InvalidSettings(errors)
            document = {
                key: merged[key] if key in errors else checked[key] for key in OPTIONS
            }
            db.execute(
                "INSERT OR REPLACE INTO endpoint_settings (id, revision, values_json) VALUES (1, ?, ?)",
                (revision + 1, json.dumps(document)),
            )
