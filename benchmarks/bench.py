"""Opt-in local end-to-end /ws/audio benchmark (GitHub issue #16).

Compares CAPTION_PROVIDER=google against openai (HTTP and WebSocket transports)
using verified public Google FLEURS Czech WAVs replayed causally at wall clock
through the real FastAPI app and real frontend DOM in headless Chromium (Playwright).
Never persists transcripts, provider responses, audio, or secrets.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import hashlib
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BENCH_DIR / "manifest.json"
HARNESS_PATH = BENCH_DIR / "harness.js"
DEFAULT_CACHE_DIR = (
    Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    / "realtime-stt-translator-benchmarks"
    / "fleurs-cs_cz-test"
)

SAMPLE_RATE = 16_000
FRAME_BYTES = 3_200  # 100 ms PCM16 LE mono (matches app MAX_AUDIO_CHUNK_BYTES)
BYTES_PER_SEC = SAMPLE_RATE * 2  # 32,000 B/s
MAX_REPEATS = 5
MAX_CLIP_SECONDS = 15.0
MAX_TOTAL_AUDIO_SECONDS = 900.0  # 15 audio-minutes cap per invocation
DEFAULT_TRAILING_SILENCE_MS = 500

CONFIGS: dict[str, dict[str, str | None]] = {
    "google": {"provider": "google", "transport": None, "key_env": "GEMINI_API_KEY"},
    "openai_http": {"provider": "openai", "transport": "http", "key_env": "OPENAI_API_KEY"},
    "openai_ws": {"provider": "openai", "transport": "websocket", "key_env": "OPENAI_API_KEY"},
}

_TRANSLATOR_RE = re.compile(r"\btranslator\s+(\{.*\})\s*$")
_LATIN_RE = re.compile(r"[A-Za-z]")
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_ALPHA_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_COUNTER_KEYS = (
    "interim_received", "final_received", "interim_started", "final_started",
    "interim_succeeded", "final_succeeded", "final_reused",
    "interim_failed", "final_failed",
    "interim_cancelled", "final_cancelled", "interim_withdrawn", "audio_bytes", "retries",
)


# --- Safety, manifest, and reproducible FLEURS download ---

def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_samples_dir(samples_dir: Path, manifest: dict[str, Any]) -> tuple[list[str], list[str]]:
    ok: list[str] = []
    bad: list[str] = []
    for clip in manifest["clips"]:
        fn, expected = str(clip["file"]), str(clip["sha256"]).lower()
        target = samples_dir / fn
        if not target.is_file():
            bad.append(f"{fn}: missing")
        elif sha256_file(target).lower() != expected:
            bad.append(f"{fn}: sha256 mismatch")
        else:
            ok.append(fn)
    return ok, bad


def fetch_fleurs(dest_dir: Path, manifest: dict[str, Any], *, timeout_s: float = 120.0) -> list[str]:
    """Stream-extract only the pinned manifest WAVs from HF split tarballs and verify SHA-256."""
    dest = dest_dir.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    ds = manifest["dataset"]
    splits_meta = ds.get("splits") or {}
    wanted_by_split: dict[str, dict[str, str]] = defaultdict(dict)
    for c in manifest["clips"]:
        fn, expected = str(c["file"]), str(c["sha256"]).lower()
        target = dest / fn
        if target.is_file() and sha256_file(target).lower() == expected:
            continue
        split = str(c.get("split") or ds.get("split", "test"))
        wanted_by_split[split][fn] = expected
    if not wanted_by_split:
        return []

    extracted: list[str] = []
    for split, wanted in wanted_by_split.items():
        archive_url = str(
            (splits_meta.get(split) or {}).get("audio_archive_url") or ds["audio_archive_url"]
        )
        req = urllib.request.Request(
            archive_url,
            headers={"User-Agent": "realtime-stt-translator-benchmark/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = Path(member.name).name
                expected = wanted.get(name)
                if expected is None:
                    continue
                src = tar.extractfile(member)
                if src is None:
                    continue
                tmp = dest / f".{name}.tmp"
                digest = hashlib.sha256()
                try:
                    with tmp.open("wb") as out:
                        while chunk := src.read(65536):
                            digest.update(chunk)
                            out.write(chunk)
                    if digest.hexdigest().lower() != expected:
                        raise ValueError(f"SHA-256 mismatch for downloaded {name}")
                    tmp.replace(dest / name)
                except BaseException:
                    tmp.unlink(missing_ok=True)
                    raise
                extracted.append(name)
                del wanted[name]
                if not wanted:
                    break
        if wanted:
            raise RuntimeError(f"Archive for split {split!r} ended before extracting: {sorted(wanted)}")
    return extracted


# --- Audio decoding (IEEE float32 + PCM16) and acoustic speech bounds ---

def read_wav_mono_float(path: Path) -> tuple[int, list[float]]:
    data = path.read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"Not a valid RIFF/WAVE file: {path.name}")
    pos, fmt, ext_tag, raw_data = 12, None, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos : pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        body = data[pos + 8 : pos + 8 + size]
        pos += 8 + size + (size % 2)
        if cid == b"fmt " and len(body) >= 16:
            fmt = struct.unpack_from("<HHIIHH", body, 0)
            if fmt[0] == 0xFFFE and len(body) >= 40:
                ext_tag = struct.unpack_from("<H", body, 24)[0]
        elif cid == b"data":
            raw_data = body
    if fmt is None or raw_data is None:
        raise ValueError(f"Missing fmt/data chunk in {path.name}")
    tag, ch, sr, _, _, bps = fmt
    if tag == 0xFFFE and ext_tag is not None:
        tag = ext_tag
    if tag == 3 and bps == 32:
        vals = [0.0 if not math.isfinite(x) else max(-1.0, min(1.0, x))
                for x in struct.unpack_from(f"<{len(raw_data) // 4}f", raw_data)]
    elif tag == 1 and bps == 16:
        vals = [max(-1.0, min(1.0, x / 32768.0))
                for x in struct.unpack_from(f"<{len(raw_data) // 2}h", raw_data)]
    else:
        raise ValueError(f"Unsupported WAV format in {path.name}: tag={tag}, bits={bps}")
    if ch == 1:
        return sr, vals
    return sr, [sum(vals[i * ch : (i + 1) * ch]) / ch for i in range(len(vals) // ch)]


def encode_pcm16(samples: Sequence[float]) -> bytes:
    ints = [
        max(-32768, min(32767, round(c * 32768) if c < 0 else round(c * 32767)))
        for c in (max(-1.0, min(1.0, x)) for x in samples)
    ]
    return struct.pack(f"<{len(ints)}h", *ints)


def estimate_speech_bounds(samples: Sequence[float], sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Adaptive DC-removed 20 ms RMS envelope with 60 ms (3-frame) click rejection."""
    n = len(samples)
    if not n:
        return {"duration_s": 0.0, "speech_onset_s": 0.0, "speech_end_s": 0.0}
    dur = n / sr
    mean = sum(samples) / n
    step = max(1, sr // 50)
    frames = [
        (i / sr, math.sqrt(sum((v - mean) ** 2 for v in samples[i : i + step]) / len(samples[i : i + step])))
        for i in range(0, n, step)
        if len(samples[i : i + step]) >= step // 2
    ]
    ordered = sorted(r for _, r in frames)
    noise = ordered[int(len(ordered) * 0.15)]
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    thr = max(noise * 3.0, noise + 0.10 * (p95 - noise), 0.004)
    w = min(3, len(frames))
    onset = next((frames[i][0] for i in range(len(frames) - w + 1)
                  if all(frames[i + k][1] >= thr for k in range(w))), 0.0)
    end = next((min(dur, frames[i][0] + 0.02) for i in range(len(frames) - 1, w - 2, -1)
                if all(frames[i - k][1] >= thr for k in range(w))), dur)
    return {"duration_s": round(dur, 3), "speech_onset_s": round(onset, 3), "speech_end_s": round(max(onset, end), 3)}


def prepare_wav(path: Path, *, trailing_silence_ms: int = DEFAULT_TRAILING_SILENCE_MS) -> tuple[bytes, dict[str, float]]:
    sr, mono = read_wav_mono_float(path)
    if sr != SAMPLE_RATE:
        ratio = sr / SAMPLE_RATE
        mono = [mono[min(len(mono) - 1, int(i * ratio))] for i in range(int(len(mono) / ratio))]
    bounds = estimate_speech_bounds(mono, SAMPLE_RATE)
    pcm = encode_pcm16(mono) + bytes(round(SAMPLE_RATE * trailing_silence_ms / 1000.0) * 2)
    return pcm, bounds


def _smoke_pcm_fixture(trailing_silence_ms: int = DEFAULT_TRAILING_SILENCE_MS) -> tuple[bytes, dict[str, float]]:
    """Minimal 2.0 s 16 kHz tone fixture (0.4 s silence + 1.2 s tone + 0.4 s silence) for --smoke."""
    lead, tone, trail = int(SAMPLE_RATE * 0.4), int(SAMPLE_RATE * 1.2), int(SAMPLE_RATE * 0.4)
    samples = [0.0] * lead + [0.22 * math.sin(2 * math.pi * 340.0 * i / SAMPLE_RATE) for i in range(tone)] + [0.0] * trail
    pcm = encode_pcm16(samples) + bytes(round(SAMPLE_RATE * trailing_silence_ms / 1000.0) * 2)
    return pcm, estimate_speech_bounds(samples, SAMPLE_RATE)


# --- Deterministic EN + RU rubric scoring and percentiles ---

def _norm(text: str, lang: str) -> str:
    s = " ".join(text.replace("\u00a0", " ").replace("\u2019", "'").replace("\u2018", "'")
                 .replace("\u2014", " ").replace("\u2013", " ").strip().lower().split())
    return s.replace("ё", "е") if lang == "ru" else s


def score_language(text: str, rules: Sequence[dict[str, str]], lang: str) -> tuple[bool, list[str]]:
    norm = _norm(text, lang)
    alpha = len(_ALPHA_RE.findall(norm))
    cyr = len(_CYRILLIC_RE.findall(norm))
    lat = len(_LATIN_RE.findall(norm))
    script_ok = alpha > 0 and (
        (lat > 0 and cyr / alpha < 0.25) if lang == "en" else (cyr > 0 and cyr / alpha >= 0.50)
    )
    missing = [r["name"] for r in rules if not re.search(r["pattern"], norm, re.IGNORECASE | re.UNICODE)]
    return script_ok and not missing, missing


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    pos = q * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] if lo == hi else xs[lo] * (1.0 - (pos - lo)) + xs[hi] * (pos - lo)


def summarize_latency(values: Iterable[float | None], denom: int) -> dict[str, Any]:
    xs = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not xs:
        return {"n": 0, "denominator": denom, "min_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None}
    return {
        "n": len(xs), "denominator": denom,
        "min_ms": round(min(xs), 1), "p50_ms": round(percentile(xs, 0.50) or 0.0, 1),
        "p95_ms": round(percentile(xs, 0.95) or 0.0, 1), "max_ms": round(max(xs), 1),
    }


def summarize_rate(n: int, denom: int) -> dict[str, Any]:
    pct = round(100.0 * n / denom, 1) if denom > 0 else None
    return {"count": n, "denominator": denom, "percent": pct}


# --- Ephemeral server & content-free diagnostics collector ---

class DiagnosticsLog:
    """Collects content-free `translator {JSON}` records from uvicorn stderr by session_id."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []

    def ingest(self, line: str) -> bool:
        m = _TRANSLATOR_RE.search(line)
        if not m:
            return False
        try:
            rec = json.loads(m.group(1))
        except json.JSONDecodeError:
            return False
        sid = rec.get("session_id")
        if not isinstance(sid, str):
            return False
        ev = rec.get("event")
        with self._cond:
            s = self._sessions.get(sid)
            if s is None:
                s = {
                    "session_id": sid, "outcome": "unclosed", "closed": False,
                    "first_stt_ms": None, "counts": dict.fromkeys(_COUNTER_KEYS, 0),
                    "queue_ms": [], "translation_ms_interim": [], "translation_ms_final": [],
                    "usage_events": [], "stt_usage": [], "errors": [],
                }
                self._sessions[sid] = s
                self._order.append(sid)
            if ev == "stt_progress" and s["first_stt_ms"] is None and type(rec.get("first_stt_ms")) is int:
                s["first_stt_ms"] = rec["first_stt_ms"]
            elif ev == "translation_succeeded":
                if rec.get("reused") is not True:
                    if type(rec.get("queue_ms")) is int:
                        s["queue_ms"].append(rec["queue_ms"])
                    if type(rec.get("translation_ms")) is int:
                        key = "translation_ms_final" if rec.get("kind") == "final" else "translation_ms_interim"
                        s[key].append(rec["translation_ms"])
            elif ev == "transcription_usage":
                s["stt_usage"].append({
                    key: rec[key] for key in ("audio_ms", "input_tokens", "output_tokens")
                    if type(rec.get(key)) is int
                })
            elif ev == "provider_usage":
                s["usage_events"].append({
                    "model": rec.get("model") or "unknown", "kind": rec.get("kind") or "unknown",
                    "input_tokens": rec["input_tokens"] if type(rec.get("input_tokens")) is int else None,
                    "output_tokens": rec["output_tokens"] if type(rec.get("output_tokens")) is int else None,
                    "cached_tokens": rec["cached_tokens"] if type(rec.get("cached_tokens")) is int else None,
                })
            elif ev in {"session_error", "session_exception", "upstream_error"}:
                code = rec.get("error_code") or rec.get("error_kind")
                if isinstance(code, str):
                    s["errors"].append(code)
            elif ev == "session_close":
                s["outcome"] = str(rec.get("outcome") or "unknown")
                for k in _COUNTER_KEYS:
                    if type(rec.get(k)) is int:
                        s["counts"][k] = rec[k]
                s["closed"] = True
            self._cond.notify_all()
        return True

    def known_ids(self) -> set[str]:
        with self._cond:
            return set(self._sessions)

    def wait_closed(self, prev_ids: set[str], timeout_s: float = 5.0) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while True:
                new_ids = [sid for sid in self._order if sid not in prev_ids]
                if new_ids and self._sessions[new_ids[-1]]["closed"]:
                    return copy.deepcopy(self._sessions[new_ids[-1]])
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return copy.deepcopy(self._sessions[new_ids[-1]]) if new_ids else None
                self._cond.wait(timeout=min(0.2, rem))


class LocalServer:
    """Runs one isolated local uvicorn server subprocess for a provider configuration."""

    def __init__(self, cfg_name: str, *, smoke: bool = False) -> None:
        self.cfg_name = cfg_name
        self.smoke = smoke
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            self.port = int(s.getsockname()[1])
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.logs = DiagnosticsLog()
        self._proc: subprocess.Popen[str] | None = None
        self._tmp: str | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> Self:
        cfg = CONFIGS[self.cfg_name]
        self._tmp = tempfile.mkdtemp(prefix=f"bench-srv-{self.cfg_name}-")
        keep = ("PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL",
                "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
                "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "VIRTUAL_ENV", "PYTHONPATH")
        env = {k: os.environ[k] for k in keep if k in os.environ}
        env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env['PYTHONPATH']}" if "PYTHONPATH" in env else str(REPO_ROOT)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHON_DOTENV_DISABLED"] = "1"
        env["CAPTION_PROVIDER"] = str(cfg["provider"])
        env["AUTH_ENABLED"] = "false"
        env["ENDPOINT_SETTINGS_PATH"] = str(Path(self._tmp) / "settings.sqlite3")
        if cfg["transport"]:
            env["OPENAI_TRANSLATION_TRANSPORT"] = str(cfg["transport"])
        if not self.smoke:
            key_env = str(cfg["key_env"])
            val = os.getenv(key_env, "").strip()
            if not val:
                raise RuntimeError(f"Missing environment variable {key_env} for config {self.cfg_name!r}")
            env[key_env] = val

        target = "benchmarks.smoke_server:app" if self.smoke else "app.main:app"
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", target, "--host", "127.0.0.1",
             "--port", str(self.port), "--log-level", "info", "--no-access-log"],
            cwd=str(REPO_ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )
        self._thread = threading.Thread(target=self._pump_stderr, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 20.0
        with httpx.Client(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    raise RuntimeError(f"Server {self.cfg_name} exited early (code={self._proc.returncode})")
                try:
                    if client.get(f"{self.base_url}/health/ready").status_code == 200:
                        return self
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)
        self.__exit__(None, None, None)
        raise RuntimeError(f"Server {self.cfg_name} did not become ready on /health/ready")

    def _pump_stderr(self) -> None:
        assert self._proc and self._proc.stderr
        for line in self._proc.stderr:
            self.logs.ingest(line)

    def __exit__(self, *_exc: object) -> None:
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=3)
        if self._thread:
            self._thread.join(timeout=2)
        if self._tmp:
            shutil.rmtree(self._tmp, ignore_errors=True)


# --- Playwright real-DOM runner & evaluation ---

async def _launch_chromium(pw: Any) -> Any:
    args = [
        "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding",
        "--disable-backgrounding-occluded-windows",
    ]
    override = os.getenv("BENCHMARK_CHROME_BIN", "").strip()
    if override:
        return await pw.chromium.launch(headless=True, args=args, executable_path=override)
    try:
        return await pw.chromium.launch(headless=True, args=args)
    except Exception:
        sys_chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
        if not sys_chrome:
            raise
        return await pw.chromium.launch(headless=True, args=args, executable_path=sys_chrome)


async def _replay_in_browser(browser: Any, base_url: str, pcm: bytes, timeout_s: float) -> dict[str, Any]:
    context = await browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        page = await context.new_page()
        await page.add_init_script(path=str(HARNESS_PATH))
        await page.goto(f"{base_url}/", wait_until="load", timeout=15_000)
        return await page.evaluate(
            "args => window.__BENCH_RUN__(args)",
            {
                "pcmBase64": base64.b64encode(pcm).decode("ascii"),
                "frameBytes": FRAME_BYTES,
                "bps": BYTES_PER_SEC,
                "timeoutMs": int(timeout_s * 1000),
            },
        )
    finally:
        await context.close()


def evaluate_trial(
    clip: dict[str, Any], bounds: dict[str, float], raw: dict[str, Any], srv: dict[str, Any] | None, rep: int
) -> dict[str, Any]:
    """Score displayed captions strictly in memory; retain only numbers, booleans, and anchor names."""
    rubric = clip["rubric"]
    onset_ms, end_ms = bounds["speech_onset_s"] * 1000.0, bounds["speech_end_s"] * 1000.0
    all_captions = list(raw.get("captions") or [])
    captions = sorted(
        (c for c in all_captions if c.get("dom_ok")),
        key=lambda c: c["displayed_ms"],
    )
    finals = [c for c in captions if c["kind"] == "final"]

    first_any_ms = first_ok_ms = None
    first_en = first_ru = first_both = False
    for c in captions:
        en, ru = str(c["en"]), str(c["ru"])
        if first_any_ms is None and en.strip() and ru.strip():
            first_any_ms = round(c["displayed_ms"] - onset_ms, 1)
        en_ok, _ = score_language(en, rubric["first_en"], "en")
        ru_ok, _ = score_language(ru, rubric["first_ru"], "ru")
        first_en, first_ru = first_en or en_ok, first_ru or ru_ok
        if en_ok and ru_ok and not first_both:
            first_both = True
            first_ok_ms = round(c["displayed_ms"] - onset_ms, 1)

    final_en = final_ru = final_both = False
    final_any_ms = final_ok_ms = None
    missing_en: list[str] = []
    missing_ru: list[str] = []
    if finals:
        final_en, missing_en = score_language(" ".join(c["en"].strip() for c in finals), rubric["final_en"], "en")
        final_ru, missing_ru = score_language(" ".join(c["ru"].strip() for c in finals), rubric["final_ru"], "ru")
        final_both = final_en and final_ru
        final_any_ms = round(finals[-1]["displayed_ms"] - end_ms, 1)
        if final_both:
            final_ok_ms = final_any_ms

    raf_ms = [round(float(c["raf_ms"]), 2) for c in captions]
    dom_ok = bool(captions) and not any(
        c.get("kind") == "final" and not c.get("dom_ok") for c in all_captions
    )
    raw.pop("captions", None)  # Discard all caption text immediately.

    srv_closed = bool(srv and srv.get("closed"))
    return {
        "clip_id": str(clip["id"]), "repeat": rep,
        "duration_s": bounds["duration_s"], "speech_onset_ms": round(onset_ms, 1), "speech_end_ms": round(end_ms, 1),
        "connect_ms": None if raw.get("connect_ms") is None else round(float(raw["connect_ms"]), 1),
        "audio_bytes": int(raw.get("audio_bytes") or 0),
        "first_any_after_onset_ms": first_any_ms, "first_correct_after_onset_ms": first_ok_ms,
        "first_en": first_en, "first_ru": first_ru, "first_both": first_both,
        "final_delivered": bool(finals), "final_any_after_speech_end_ms": final_any_ms,
        "final_correct_after_speech_end_ms": final_ok_ms,
        "final_en": final_en, "final_ru": final_ru, "final_both": final_both,
        "final_missing_en": missing_en, "final_missing_ru": missing_ru,
        "dom_verified": dom_ok, "raf_ms": raf_ms,
        "client_errors": list(raw.get("errors") or []), "fatal": raw.get("fatal"),
        "server_session_closed": srv_closed,
        "server_outcome": srv["outcome"] if srv_closed else ("unclosed" if srv else "missing"),
    }


def aggregate_config(cfg_name: str, trials: list[dict[str, Any]], sessions: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(trials)
    closed_sessions = [s for s in sessions if s.get("closed")]
    unclosed_sessions = [s for s in sessions if not s.get("closed")]
    sessions_unclosed = len(unclosed_sessions)
    sessions_missing = max(0, total - len(sessions))
    sessions_uncaptured = sessions_unclosed + sessions_missing

    counts = dict.fromkeys(_COUNTER_KEYS, 0)
    first_stt, queue_ms, tr_int, tr_fin = [], [], [], []
    outcomes: dict[str, int] = defaultdict(int)
    errors: dict[str, int] = defaultdict(int)
    token_totals = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
    field_reported = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
    usage_n = 0
    by_model: dict[str, dict[str, int | None]] = {}

    for s in sessions:
        outcomes[s["outcome"] if s.get("closed") else "unclosed"] += 1
        first_stt.append(s["first_stt_ms"])
        queue_ms.extend(s["queue_ms"])
        tr_int.extend(s["translation_ms_interim"])
        tr_fin.extend(s["translation_ms_final"])
        for e in s["errors"]:
            errors[e] += 1
    if sessions_missing > 0:
        outcomes["missing"] += sessions_missing

    # Usage numerator and PCM denominator are both restricted strictly to closed
    # sessions so unclosed sessions never skew per-audio-minute rates.
    for s in closed_sessions:
        for k in _COUNTER_KEYS:
            counts[k] += s["counts"].get(k, 0)
        for u in s["usage_events"]:
            usage_n += 1
            b = by_model.setdefault(
                f"{u['model']}:{u['kind']}",
                {"events": 0, "input_tokens": None, "output_tokens": None, "cached_tokens": None},
            )
            b["events"] = (b["events"] or 0) + 1
            for field in ("input_tokens", "output_tokens", "cached_tokens"):
                val = u.get(field)
                if type(val) is int:
                    field_reported[field] += 1
                    token_totals[field] += val
                    b[field] = val if b[field] is None else b[field] + val

    excluded_unclosed_usage = sum(len(s.get("usage_events", [])) for s in unclosed_sessions)
    excluded_unclosed_stt = sum(len(s.get("stt_usage", [])) for s in unclosed_sessions)

    audio_s = counts["audio_bytes"] / BYTES_PER_SEC
    audio_m = audio_s / 60.0

    def per_min(x: float) -> float | None:
        return round(x / audio_m, 1) if audio_m > 0 else None

    rafs = [ms for t in trials for ms in t["raf_ms"]]
    stt_usage = [entry for session in closed_sessions for entry in session.get("stt_usage", [])]
    stt_per_minute = {
        key: per_min(sum(e[key] for e in stt_usage if key in e))
        if any(key in e for e in stt_usage) else None
        for key in ("audio_ms", "input_tokens", "output_tokens")
    }

    started = counts["interim_started"] + counts["final_started"]
    succeeded = counts["interim_succeeded"] + counts["final_succeeded"]
    missing_provider_usage_calls = max(0, succeeded - usage_n)
    missing_metadata = {
        "provider_usage_missing_for_succeeded_calls": missing_provider_usage_calls,
        "input_tokens_missing_events": usage_n - field_reported["input_tokens"],
        "output_tokens_missing_events": usage_n - field_reported["output_tokens"],
        "cached_tokens_missing_events": usage_n - field_reported["cached_tokens"],
    }

    unknown_billing = [
        "USD cost is marked unknown; apply current provider rate cards (incl. service_tier='fast' and cached tokens) to observed counters.",
        "OpenAI transcription usage is included when the completed item reports duration or tokens. Forwarded PCM duration is available for closed sessions on all providers.",
        "Cancelled, timed-out, failed, and retried translation requests emit no provider_usage event but may still incur provider charges.",
        "Absent provider_usage events or omitted token fields (input_tokens, output_tokens, cached_tokens) are reported as unknown (null / n/a), never assumed to be zero.",
    ]
    if cfg_name == "google":
        unknown_billing.append(
            "Gemini output_tokens includes thoughts_token_count when reported in usage_metadata; missing thinking/output/cached metadata and Gemini Live STT audio/token usage are unknown."
        )
    if cfg_name == "openai_ws":
        unknown_billing.append("OpenAI WS warmup (response.create with generate=false) emits no provider_usage event.")
    if cfg_name.startswith("openai_"):
        unknown_billing.append("OpenAIAudioSession resamples to 24 kHz and pads final tails <100 ms to 100 ms before commit.")
    if sessions_uncaptured > 0:
        unknown_billing.append(
            f"{sessions_uncaptured}/{total} trial session(s) were not captured as closed "
            f"({sessions_unclosed} unclosed, {sessions_missing} missing); their usage "
            f"({excluded_unclosed_usage} provider_usage, {excluded_unclosed_stt} stt_usage) and PCM are excluded from usage rates."
        )
    if missing_provider_usage_calls > 0:
        unknown_billing.append(
            f"{missing_provider_usage_calls}/{succeeded} succeeded translation call(s) emitted no provider_usage metadata; their token usage is unknown."
        )
    for field in ("input_tokens", "output_tokens", "cached_tokens"):
        if 0 < field_reported[field] < usage_n:
            unknown_billing.append(
                f"{usage_n - field_reported[field]}/{usage_n} provider_usage event(s) omitted {field}; missing values are unknown and not counted as zero."
            )

    in_tok = token_totals["input_tokens"] if field_reported["input_tokens"] > 0 else None
    cache_tok = token_totals["cached_tokens"] if field_reported["cached_tokens"] > 0 else None
    out_tok = token_totals["output_tokens"] if field_reported["output_tokens"] > 0 else None

    return {
        "config": cfg_name,
        "trials_total": total,
        "latency": {
            "first_correct_after_onset_ms": summarize_latency((t["first_correct_after_onset_ms"] for t in trials), total),
            "first_any_after_onset_ms": summarize_latency((t["first_any_after_onset_ms"] for t in trials), total),
            "final_correct_after_speech_end_ms": summarize_latency((t["final_correct_after_speech_end_ms"] for t in trials), total),
            "final_any_after_speech_end_ms": summarize_latency((t["final_any_after_speech_end_ms"] for t in trials), total),
            "session_connect_ms": summarize_latency((t["connect_ms"] for t in trials), total),
            "frontend_raf_ms": summarize_latency(rafs, len(rafs)),
        },
        "correctness": {
            "first_en": summarize_rate(sum(t["first_en"] for t in trials), total),
            "first_ru": summarize_rate(sum(t["first_ru"] for t in trials), total),
            "first_both": summarize_rate(sum(t["first_both"] for t in trials), total),
            "final_en": summarize_rate(sum(t["final_en"] for t in trials), total),
            "final_ru": summarize_rate(sum(t["final_ru"] for t in trials), total),
            "final_both": summarize_rate(sum(t["final_both"] for t in trials), total),
            "final_delivered": summarize_rate(sum(t["final_delivered"] for t in trials), total),
            "dom_verified": summarize_rate(sum(t["dom_verified"] for t in trials), total),
        },
        "diagnostics": {
            "first_stt_ms": summarize_latency(first_stt, total),
            "queue_ms": summarize_latency(queue_ms, len(queue_ms)),
            "translation_ms_interim": summarize_latency(tr_int, len(tr_int)),
            "translation_ms_final": summarize_latency(tr_fin, len(tr_fin)),
            "final_reused": counts["final_reused"],
            "outcomes": dict(outcomes),
            "errors": dict(errors),
        },
        "usage": {
            "sessions_expected": total,
            "sessions_captured": len(closed_sessions),
            "sessions_unclosed": sessions_unclosed,
            "sessions_missing": sessions_missing,
            "sessions_uncaptured": sessions_uncaptured,
            "excluded_unclosed_usage_events": excluded_unclosed_usage,
            "excluded_unclosed_stt_usage_items": excluded_unclosed_stt,
            "audio_seconds": round(audio_s, 2), "audio_minutes": round(audio_m, 4),
            "stt_usage_items": len(stt_usage), "stt_reported_per_audio_min": stt_per_minute,
            "provider_usage_events": usage_n, "usage_events_per_audio_min": per_min(usage_n),
            "input_tokens": in_tok,
            "cached_tokens": cache_tok,
            "output_tokens": out_tok,
            "input_tokens_per_audio_min": per_min(in_tok) if in_tok is not None else None,
            "cached_tokens_per_audio_min": per_min(cache_tok) if cache_tok is not None else None,
            "output_tokens_per_audio_min": per_min(out_tok) if out_tok is not None else None,
            "started": started,
            "succeeded": succeeded,
            "failed": counts["interim_failed"] + counts["final_failed"],
            "cancelled": counts["interim_cancelled"] + counts["final_cancelled"],
            "retries": counts["retries"],
            "final_reused": counts["final_reused"],
            "missing_metadata": missing_metadata,
            "by_model_kind": by_model,
            "billing": {"usd_estimated": None, "status": "unknown_requires_provider_rate_card", "unknown": unknown_billing},
        },
        "trials": trials,
    }


def render_markdown(report: dict[str, Any]) -> str:
    def fmt_lat(s: dict[str, Any]) -> str:
        if not s["n"]:
            return f"n/a (0/{s['denominator']})"
        return f"p50={s['p50_ms']:.0f}ms / p95={s['p95_ms']:.0f}ms ({s['n']}/{s['denominator']})"

    def fmt_rate(s: dict[str, Any]) -> str:
        return "n/a" if s["percent"] is None else f"{s['count']}/{s['denominator']} ({s['percent']:.1f}%)"

    def fmt_num(v: float | None) -> str:
        return "n/a" if v is None else f"{v:,.1f}"

    def fmt_audio(u: dict[str, Any]) -> str:
        base = f"{u['audio_seconds']:.1f}s ({u['sessions_captured']}/{u['sessions_expected']})"
        return f"{base}, {u['sessions_uncaptured']} uncaptured" if u["sessions_uncaptured"] else base

    ds = report["dataset"]
    out = ["# `/ws/audio` Live Caption Benchmark", ""]
    if report["mode"] != "live":
        out += ["> **OFFLINE SMOKE SELF-TEST:** Uses `benchmarks/smoke_server.py` fixtures; **not** real provider measurements.", ""]
    out += [
        f"- **UTC:** `{report['generated_at_utc']}` | **Mode:** `{report['mode']}` | **Dataset:** `{ds['name']}` `{ds['config']}/{ds['split']}` `@{ds['revision'][:12]}` (`{ds['license']}`) — {report['clips_count']} clip(s) × {report['repeats']} repeat(s)",
        "- **Privacy:** Content-free aggregates only (no transcripts, translations, audio, or secrets persisted).",
        "",
        "| Config | First Correct EN+RU (after onset) | Final Correct EN+RU (after speech end) | First EN / RU / Both | Final EN / RU / Both | Connect | DOM rAF |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in report["results"]:
        la, co = r["latency"], r["correctness"]
        out.append(
            f"| `{r['config']}` | {fmt_lat(la['first_correct_after_onset_ms'])} | {fmt_lat(la['final_correct_after_speech_end_ms'])} "
            f"| {fmt_rate(co['first_en'])} / {fmt_rate(co['first_ru'])} / **{fmt_rate(co['first_both'])}** "
            f"| {fmt_rate(co['final_en'])} / {fmt_rate(co['final_ru'])} / **{fmt_rate(co['final_both'])}** "
            f"| {fmt_lat(la['session_connect_ms'])} | {fmt_lat(la['frontend_raf_ms'])} |"
        )
    out += [
        "",
        "| Config | STT (from first server PCM) | Queue | Translator (interim / final) | Audio (closed sess) | Translation tokens/min (in / cached / out) | Calls (ok/fail/cancel/retry) | Final Reused | Billing |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    uncaptured_notes: list[str] = []
    for r in report["results"]:
        d, u = r["diagnostics"], r["usage"]
        out.append(
            f"| `{r['config']}` | {fmt_lat(d['first_stt_ms'])} | {fmt_lat(d['queue_ms'])} "
            f"| {fmt_lat(d['translation_ms_interim'])} ; {fmt_lat(d['translation_ms_final'])} "
            f"| {fmt_audio(u)} | {fmt_num(u['input_tokens_per_audio_min'])} / {fmt_num(u['cached_tokens_per_audio_min'])} / {fmt_num(u['output_tokens_per_audio_min'])} "
            f"| {u['succeeded']}/{u['failed']}/{u['cancelled']}/{u['retries']} | {u['final_reused']} | `{u['billing']['status']}` |"
        )
        if u["sessions_uncaptured"] > 0:
            uncaptured_notes.append(
                f"- `{r['config']}`: {u['sessions_uncaptured']}/{u['sessions_expected']} session(s) uncaptured "
                f"({u['sessions_unclosed']} unclosed, {u['sessions_missing']} missing); excluded from usage and PCM rates."
            )
    if uncaptured_notes:
        out += ["", "**Uncaptured sessions:**", *uncaptured_notes]
    out += ["", "**Unknown billing components:**"]
    seen: set[str] = set()
    for r in report["results"]:
        for note in r["usage"]["billing"]["unknown"]:
            if note not in seen:
                seen.add(note)
                out.append(f"- {note}")
    return "\n".join(out)


async def run_benchmark(
    *,
    configs: Sequence[str],
    samples_dir: Path | None,
    repeats: int,
    clip_ids: Sequence[str] | None = None,
    trailing_silence_ms: int = DEFAULT_TRAILING_SILENCE_MS,
    smoke: bool = False,
    progress: Any = sys.stderr,
) -> dict[str, Any]:
    if not 1 <= repeats <= MAX_REPEATS:
        raise ValueError(f"--repeats must be in 1..{MAX_REPEATS}")
    if not 0 <= trailing_silence_ms <= MAX_CLIP_SECONDS * 1000:
        raise ValueError(f"Trailing silence must fit within {MAX_CLIP_SECONDS:g} seconds per clip")
    if any(c not in CONFIGS for c in configs):
        raise ValueError(f"Unknown config(s); choose from {tuple(CONFIGS)}")
    if not smoke:
        missing = sorted({str(CONFIGS[c]["key_env"]) for c in configs if not os.getenv(str(CONFIGS[c]["key_env"]), "").strip()})
        if missing:
            raise RuntimeError(f"Missing required env var(s): {', '.join(missing)} (export them or use --smoke)")

    manifest = load_manifest()
    if smoke:
        clip = next(c for c in manifest["clips"] if c["id"] == "1827")
        items = [(clip, *_smoke_pcm_fixture(trailing_silence_ms))]
    else:
        safe_dir = (samples_dir or DEFAULT_CACHE_DIR).expanduser().resolve()
        clips = [c for c in manifest["clips"] if not clip_ids or c["id"] in set(clip_ids)]
        if not clips:
            raise ValueError("No matching clips found in manifest.json")
        items = []
        for clip in clips:
            wav = safe_dir / clip["file"]
            if not wav.is_file():
                raise FileNotFoundError(f"Missing {clip['file']}. Run `python -m benchmarks.bench --fetch` first.")
            if sha256_file(wav).lower() != str(clip["sha256"]).lower():
                raise ValueError(f"SHA-256 mismatch on {clip['file']}; only unmodified public FLEURS clips are allowed.")
            pcm, bounds = prepare_wav(wav, trailing_silence_ms=trailing_silence_ms)
            if bounds["duration_s"] > MAX_CLIP_SECONDS:
                raise ValueError(f"Clip {clip['file']} exceeds {MAX_CLIP_SECONDS}s bound")
            items.append((clip, pcm, bounds))

    total_audio_s = sum(len(pcm) / BYTES_PER_SEC for _, pcm, _ in items) * repeats * len(configs)
    if total_audio_s > MAX_TOTAL_AUDIO_SECONDS:
        raise ValueError(f"Planned audio ({total_audio_s:.1f}s) exceeds {MAX_TOTAL_AUDIO_SECONDS:.0f}s safety cap")

    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is required for real DOM display benchmarking. "
            "Install benchmark-only dep: `pip install -r benchmarks/requirements.txt`."
        ) from exc

    results: list[dict[str, Any]] = []
    async with async_playwright() as pw:
        browser = await _launch_chromium(pw)
        try:
            for cfg_name in configs:
                if progress:
                    print(f"[{cfg_name}] starting ({'smoke' if smoke else 'live'}, {len(items)} clip(s) x {repeats})...", file=progress, flush=True)
                trials, sessions = [], []
                with LocalServer(cfg_name, smoke=smoke) as srv:
                    for rep in range(1, repeats + 1):
                        for clip, pcm, bounds in items:
                            prev = srv.logs.known_ids()
                            timeout_s = max(25.0, len(pcm) / BYTES_PER_SEC + 25.0)
                            raw = await _replay_in_browser(browser, srv.base_url, pcm, timeout_s)
                            sess = await asyncio.to_thread(srv.logs.wait_closed, prev, 5.0)
                            if sess:
                                sessions.append(sess)
                            trial = evaluate_trial(clip, bounds, raw, sess, rep)
                            trials.append(trial)
                            if progress:
                                print(
                                    f"  [{cfg_name}] rep={rep}/{repeats} clip={clip['id']} "
                                    f"first={trial['first_both']}({trial['first_correct_after_onset_ms']}ms) "
                                    f"final={trial['final_both']}({trial['final_correct_after_speech_end_ms']}ms) "
                                    f"dom={trial['dom_verified']} outcome={trial['server_outcome']}",
                                    file=progress, flush=True,
                                )
                results.append(aggregate_config(cfg_name, trials, sessions))
        finally:
            await browser.close()

    ds = manifest["dataset"]
    return {
        "schema_version": 1,
        "mode": "offline_smoke" if smoke else "live",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "clips_count": len(items),
        "repeats": repeats,
        "trailing_silence_ms": trailing_silence_ms,
        "dataset": {k: ds[k] for k in ("name", "config", "split", "revision", "license", "citation")},
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Opt-in local /ws/audio benchmark (Playwright Chromium DOM + rAF).")
    p.add_argument("--fetch", action="store_true", help="Download and SHA-256-verify the 8 pinned FLEURS cs_cz clips.")
    p.add_argument("--verify-only", action="store_true", help="Verify SHA-256 checksums in --samples-dir without downloading.")
    p.add_argument("--smoke", action="store_true", help="Run offline deterministic smoke self-test (zero paid API calls).")
    p.add_argument("--configs", nargs="+", choices=tuple(CONFIGS), default=list(CONFIGS))
    p.add_argument("--samples-dir", type=Path, default=None, help=f"Verified FLEURS WAV directory (default: {DEFAULT_CACHE_DIR}).")
    p.add_argument("--repeats", type=int, default=None, help=f"Repeats per clip (1..{MAX_REPEATS}; default: 2 live, 1 smoke).")
    p.add_argument("--clips", nargs="+", default=None, help="Optional subset of manifest clip IDs.")
    p.add_argument("--trailing-silence-ms", type=int, default=DEFAULT_TRAILING_SILENCE_MS)
    p.add_argument("--output-json", type=Path, default=None, help="Optional path for content-free JSON report.")
    args = p.parse_args(argv)

    manifest = load_manifest()
    if args.verify_only or args.fetch:
        target = (args.samples_dir or DEFAULT_CACHE_DIR).expanduser().resolve()
        if args.fetch:
            got = fetch_fleurs(target, manifest)
            print(f"Downloaded and verified {len(got)} new clip(s).")
        ok, bad = verify_samples_dir(target, manifest)
        print(f"Verified {len(ok)}/{len(manifest['clips'])} clips ({manifest['dataset']['name']} @{manifest['dataset']['revision'][:12]}, {manifest['dataset']['license']}).")
        for err in bad:
            print(f"  - {err}", file=sys.stderr)
        return 1 if bad else 0

    repeats = args.repeats if args.repeats is not None else (1 if args.smoke else 2)
    report = asyncio.run(run_benchmark(
        configs=args.configs, samples_dir=args.samples_dir, repeats=repeats,
        clip_ids=args.clips, trailing_silence_ms=args.trailing_silence_ms, smoke=args.smoke,
    ))
    print(render_markdown(report))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
