"""Offline self-test suite for benchmarks/ (zero paid API calls)."""

from __future__ import annotations

import asyncio
import json
import math
import struct
from pathlib import Path

import pytest

from benchmarks.bench import (
    DEFAULT_TRAILING_SILENCE_MS,
    MANIFEST_PATH,
    MAX_REPEATS,
    DiagnosticsLog,
    aggregate_config,
    encode_pcm16,
    evaluate_trial,
    estimate_speech_bounds,
    load_manifest,
    percentile,
    prepare_wav,
    render_markdown,
    run_benchmark,
    score_language,
    summarize_latency,
)


def _write_wav(path: Path, samples: list[float], *, ieee_float: bool = False, sr: int = 16000) -> None:
    raw = struct.pack(f"<{len(samples)}f", *samples) if ieee_float else encode_pcm16(samples)
    bps, tag = (32, 3) if ieee_float else (16, 1)
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(raw), b"WAVE", b"fmt ", 16,
        tag, 1, sr, sr * (bps // 8), bps // 8, bps, b"data", len(raw),
    )
    path.write_bytes(hdr + raw)


def test_manifest_pinned_cited_and_all_references_pass_rubric():
    manifest = load_manifest(MANIFEST_PATH)
    ds = manifest["dataset"]
    assert ds["name"] == "google/fleurs" and ds["config"] == "cs_cz" and ds["split"] == "test"
    assert len(ds["revision"]) == 40 and ds["license"] == "CC-BY-4.0" and "Conneau" in ds["citation"]
    assert 5 <= len(manifest["clips"]) <= 8

    for clip in manifest["clips"]:
        assert len(clip["sha256"]) == 64
        assert 0 < clip["speech_onset_s"] < clip["speech_end_s"] < clip["duration_s"]
        r = clip["rubric"]
        assert score_language(clip["reference_en"], r["first_en"], "en")[0]
        assert score_language(clip["reference_ru"], r["first_ru"], "ru")[0]
        assert score_language(clip["reference_en"], r["final_en"], "en")[0]
        assert score_language(clip["reference_ru"], r["final_ru"], "ru")[0]

    by_id = {c["id"]: c["rubric"] for c in manifest["clips"]}
    # Partial onset passes first, fails final.
    assert score_language("Casablanca is one of the least interesting", by_id["1945"]["first_en"], "en")[0]
    assert not score_language("Casablanca is one of the least interesting", by_id["1945"]["final_en"], "en")[0]
    # Dropped negation fails both languages.
    assert not score_language("He could take the medicine for pain; drugs are banned at the Games.", by_id["1697"]["final_en"], "en")[0]
    assert not score_language("Он смог принять лекарство от боли, препараты запрещены на Играх.", by_id["1697"]["final_ru"], "ru")[0]
    # Wrong number fails; 11:35 pm & Russian ё->е pass; swapped scripts fail.
    assert not score_language("The crust is 80 km on the near side and 100 km on the far side.", by_id["1827"]["final_en"], "en")[0]
    assert score_language("Fire rescue crews doused the fire by 11:35 pm.", by_id["1748"]["final_en"], "en")[0]
    assert score_language("Пожарные расчёты потушили пожар в 23:35.", by_id["1748"]["final_ru"], "ru")[0]
    assert not score_language("Пожарные потушили огонь в 23:35.", by_id["1748"]["final_en"], "en")[0]


def test_ieee_float32_and_pcm16_wav_loading_and_click_resistant_bounds(tmp_path: Path):
    sr = 16_000
    samples = [0.0] * 8000
    for i in range(160):  # 10 ms transient click (< 60 ms hysteresis)
        samples[320 + i] = 0.4
    samples += [0.25 * math.sin(2 * math.pi * 400.0 * i / sr) for i in range(16_000)] + [0.0] * 8000

    f32 = tmp_path / "fleurs.wav"
    _write_wav(f32, samples, ieee_float=True)
    pcm, bounds = prepare_wav(f32, trailing_silence_ms=DEFAULT_TRAILING_SILENCE_MS)
    assert bounds["duration_s"] == pytest.approx(2.0, abs=0.01)
    assert bounds["speech_onset_s"] == pytest.approx(0.50, abs=0.04)
    assert bounds["speech_end_s"] == pytest.approx(1.50, abs=0.04)
    assert len(pcm) == int(2.5 * 32_000)

    i16 = tmp_path / "pcm16.wav"
    _write_wav(i16, samples, ieee_float=False)
    _, bounds2 = prepare_wav(i16, trailing_silence_ms=0)
    assert bounds2["speech_onset_s"] == pytest.approx(0.50, abs=0.04)
    assert estimate_speech_bounds([], sr)["duration_s"] == 0.0


def test_percentiles_diagnostics_usage_and_unknown_billing():
    assert percentile([], 0.5) is None
    assert percentile([10, 20, 30, 40], 0.5) == 25.0
    assert percentile([10, 20, 30, 40], 0.95) == pytest.approx(38.5)
    assert summarize_latency([None, None], 3)["p50_ms"] is None

    log = DiagnosticsLog()
    for line in (
        'INFO: translator {"event":"stt_progress","first_stt_ms":830,"session_id":"s1"}',
        'INFO: translator {"event":"transcription_usage","audio_ms":5000,"session_id":"s1"}',
        'INFO: translator {"cached_tokens":64,"event":"provider_usage","input_tokens":104,"kind":"interim","model":"gpt-6-luna","output_tokens":28,"session_id":"s1"}',
        'INFO: translator {"event":"translation_succeeded","kind":"interim","queue_ms":5,"session_id":"s1","translation_ms":160}',
        'INFO: translator {"cached_tokens":64,"event":"provider_usage","input_tokens":120,"kind":"final","model":"gpt-6-luna","output_tokens":40,"session_id":"s1"}',
        'INFO: translator {"event":"translation_succeeded","kind":"final","queue_ms":2,"session_id":"s1","translation_ms":140}',
        'INFO: translator {"audio_bytes":192000,"event":"session_close","final_started":1,"final_succeeded":1,"interim_started":1,"interim_succeeded":1,"outcome":"completed","retries":0,"session_id":"s1"}',
    ):
        assert log.ingest(line)
    sess = log.wait_closed(set(), timeout_s=1.0)
    assert sess is not None
    trial = {
        "speech_onset_ms": 500.0, "connect_ms": 40.0, "raf_ms": [6.0, 7.0],
        "first_correct_after_onset_ms": 600.0, "first_any_after_onset_ms": 600.0,
        "final_correct_after_speech_end_ms": 400.0, "final_any_after_speech_end_ms": 400.0,
        "first_en": True, "first_ru": True, "first_both": True,
        "final_en": True, "final_ru": True, "final_both": True,
        "final_delivered": True, "dom_verified": True,
    }
    agg = aggregate_config("openai_ws", [trial], [sess])
    assert agg["diagnostics"]["first_stt_ms"]["p50_ms"] == 830.0
    assert agg["usage"]["stt_reported_per_audio_min"] == {
        "audio_ms": 50_000.0, "input_tokens": None, "output_tokens": None
    }
    assert agg["usage"]["input_tokens_per_audio_min"] == pytest.approx(2240.0)
    assert agg["usage"]["cached_tokens_per_audio_min"] == pytest.approx(1280.0)
    assert agg["usage"]["billing"]["usd_estimated"] is None
    assert any("warmup" in x.lower() for x in agg["usage"]["billing"]["unknown"])


def test_preview_replaced_before_animation_frame_is_excluded_from_display_latency():
    clip = load_manifest()["clips"][0]
    raw = {"captions": [{
        "kind": "interim", "en": clip["reference_en"], "ru": clip["reference_ru"],
        "displayed_ms": 300, "raf_ms": 9, "dom_ok": False,
    }]}
    trial = evaluate_trial(clip, {"speech_onset_s": 0.1, "speech_end_s": 0.8, "duration_s": 1}, raw, None, 1)
    assert not trial["dom_verified"] and not trial["first_both"]
    assert trial["first_correct_after_onset_ms"] is None


def test_rejects_tampered_audio_invalid_duration_and_missing_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        asyncio.run(run_benchmark(configs=["google"], samples_dir=tmp_path, repeats=1, smoke=False, progress=None))

    with pytest.raises(ValueError, match="--repeats"):
        asyncio.run(run_benchmark(configs=["google"], samples_dir=None, repeats=MAX_REPEATS + 1, smoke=True, progress=None))

    monkeypatch.setenv("GEMINI_API_KEY", "test-only-never-called")
    manifest = load_manifest(MANIFEST_PATH)
    bad_dir = tmp_path / "public_clips"
    bad_dir.mkdir()
    _write_wav(bad_dir / manifest["clips"][0]["file"], [0.0] * 1600)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        asyncio.run(run_benchmark(
            configs=["google"], samples_dir=bad_dir, repeats=1,
            clip_ids=[manifest["clips"][0]["id"]], smoke=False, progress=None,
        ))


def test_offline_playwright_smoke_end_to_end_and_zero_text_persisted():
    pytest.importorskip("playwright")
    report = asyncio.run(run_benchmark(
        configs=["google", "openai_http", "openai_ws"],
        samples_dir=None, repeats=1, trailing_silence_ms=300, smoke=True, progress=None,
    ))
    assert report["mode"] == "offline_smoke"
    assert len(report["results"]) == 3
    for cfg in report["results"]:
        assert cfg["correctness"]["dom_verified"]["count"] == 1
        assert cfg["correctness"]["first_both"]["count"] == 1
        assert cfg["correctness"]["final_both"]["count"] == 1
        assert cfg["latency"]["frontend_raf_ms"]["n"] >= 2
        assert cfg["usage"]["input_tokens"] > 0
        assert cfg["usage"]["billing"]["usd_estimated"] is None

    serialized = json.dumps(report, ensure_ascii=False) + "\n" + render_markdown(report)
    for leaked in ("The crust is", "Кора имеет", "Kůra je silná", "offline-smoke-fixture"):
        assert leaked not in serialized
