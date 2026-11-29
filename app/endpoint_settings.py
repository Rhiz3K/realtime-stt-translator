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
    """Storage is inaccessible or its contents could not be validated."""


def _validated(raw: dict) -> EndpointSettings:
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
    if errors:
        raise InvalidSettings(errors)
    return EndpointSettings(**values)


class SettingsStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connection(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS endpoint_settings "
                    "(id INTEGER PRIMARY KEY CHECK (id = 1), revision INTEGER NOT NULL, values_json TEXT NOT NULL)"
                )
                yield db
        except (OSError, sqlite3.Error) as exc:
            raise SettingsUnavailable from exc

    @staticmethod
    def _read(db: sqlite3.Connection) -> tuple[EndpointSettings, int]:
        row = db.execute(
            "SELECT values_json, revision FROM endpoint_settings WHERE id = 1"
        ).fetchone()
        if row is None:
            return DEFAULTS, 0
        try:
            saved = json.loads(row[0])
            return _validated(asdict(DEFAULTS) | saved), row[1]
        except (TypeError, ValueError) as exc:
            raise SettingsUnavailable from exc

    def load(self) -> tuple[EndpointSettings, int]:
        # Existing deployments can use defaults on a read-only filesystem until the first edit.
        try:
            self.path.stat()
        except FileNotFoundError:
            return DEFAULTS, 0
        except OSError as exc:
            raise SettingsUnavailable from exc
        with self._connection() as db:
            return self._read(db)

    def save(self, values: dict[str, str], revision: int) -> None:
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            current, actual_revision = self._read(db)
            if revision != actual_revision:
                raise SettingsConflict
            settings = _validated(asdict(current) | values)
            db.execute(
                "INSERT OR REPLACE INTO endpoint_settings (id, revision, values_json) VALUES (1, ?, ?)",
                (revision + 1, json.dumps(asdict(settings))),
            )
