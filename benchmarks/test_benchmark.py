"""Offline self-test suite for benchmarks/ (zero paid API calls)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import struct
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.google_turns import check_session

from benchmarks.bench import (
    BYTES_PER_SEC,
    DEFAULT_TRAILING_SILENCE_MS,
    FRAME_BYTES,
    HARNESS_PATH,
    MANIFEST_PATH,
    MAX_CLIP_SECONDS,
    MAX_REPEATS,
    DiagnosticsLog,
    LocalServer,
    _launch_chromium,
    aggregate_config,
    encode_pcm16,
    estimate_speech_bounds,
    evaluate_trial,
    fetch_fleurs,
    load_manifest,
    percentile,
    prepare_wav,
    render_markdown,
    run_benchmark,
    score_language,
    sha256_file,
    summarize_latency,
    verify_samples_dir,
)


def _write_wav(path: Path, samples: list[float], *, ieee_float: bool = False, sr: int = 16000) -> None:
    raw = struct.pack(f"<{len(samples)}f", *samples) if ieee_float else encode_pcm16(samples)
    bps, tag = (32, 3) if ieee_float else (16, 1)
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(raw), b"WAVE", b"fmt ", 16,
        tag, 1, sr, sr * (bps // 8), bps // 8, bps, b"data", len(raw),
    )
    path.write_bytes(hdr + raw)


@pytest.mark.parametrize(("second", "verdict"), [
    ("Hasiči uhasili oheň.", "passed"),
    ("Casablanca leží v Maroku. Hasiči uhasili oheň.", "first_turn_repeated"),
    ("Jiná věta.", "inconclusive"),
])
def test_two_turn_check_distinguishes_independent_finals_from_cumulative_text(second, verdict):
    class Session:
        def __init__(self):
            self.finals = iter(("Casablanca leží v Maroku.", second))
            self.events = asyncio.Queue()

        async def send_realtime_input(self, **fields):
            if "activity_end" in fields:
                self.events.put_nowait(next(self.finals))

        async def receive(self):
            transcript = SimpleNamespace(text=await self.events.get())
            yield SimpleNamespace(server_content=SimpleNamespace(
                input_transcription=transcript, generation_complete=True,
            ))

    async def check():
        assert await asyncio.wait_for(check_session(Session(), [bytes(2), bytes(2)]), 1) == verdict

    asyncio.run(check())


def test_manifest_pinned_cited_and_all_references_pass_rubric():
    manifest = load_manifest(MANIFEST_PATH)
    ds = manifest["dataset"]
    assert ds["name"] == "google/fleurs" and ds["config"] == "cs_cz" and ds["split"] == "test+train"
    assert len(ds["revision"]) == 40 and ds["license"] == "CC-BY-4.0" and "Conneau" in ds["citation"]
    assert set(ds["splits"]) == {"test", "train"}
    for split_meta in ds["splits"].values():
        assert len(split_meta["audio_archive_sha256"]) == 64
        assert len(split_meta["metadata_tsv_git_oid"]) == 40
    assert 5 <= len(manifest["clips"]) <= 8

    genders = {c["speaker_gender"] for c in manifest["clips"]}
    assert {"MALE", "FEMALE"} <= genders
    active_durations = [round(c["speech_end_s"] - c["speech_onset_s"], 3) for c in manifest["clips"]]
    assert any(d < 3.0 for d in active_durations)
    assert any(12.0 < c["duration_s"] <= MAX_CLIP_SECONDS for c in manifest["clips"])

    for clip in manifest["clips"]:
        assert clip["split"] in ds["splits"]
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
    # Official FLEURS parallel references for new female short & long clips pass; truncated/wrong fail.
    assert score_language(
        "There are many things you have to take into consideration before and when you travel somewhere.",
        by_id["819"]["final_en"], "en",
    )[0]
    assert score_language(
        "Перед тем, как вы отправитесь в путешествие, и во время него вам нужно учитывать множество вещей.",
        by_id["819"]["final_ru"], "ru",
    )[0]
    assert score_language("Before and during the trip", by_id["819"]["first_en"], "en")[0]
    assert not score_language("Before and during the trip", by_id["819"]["final_en"], "en")[0]
    assert score_language(
        "Turkey's area makes it the world's 37th-largest country, and is about the size of Metropolitan France and the United Kingdom combined.",
        by_id["431"]["final_en"], "en",
    )[0]
    assert score_language(
        "Турция занимает 37-е место в мире по величине территории. Она примерно размера Метрополии Франции и Великобритании вместе взятых.",
        by_id["431"]["final_ru"], "ru",
    )[0]
    assert score_language("By area, Turkey is the 37th largest country in the world.", by_id["431"]["first_en"], "en")[0]
    assert not score_language("By area, Turkey is the 37th largest country in the world.", by_id["431"]["final_en"], "en")[0]


def test_manifest_regex_regressions_for_review_variants():
    by_id = {c["id"]: c["rubric"] for c in load_manifest(MANIFEST_PATH)["clips"]}

    combined = "Turkey is the 37th largest in the world, roughly the size of France and the U.K. combined."
    assert score_language(combined, by_id["431"]["final_en"], "en")[0]
    assert "uk" in score_language(combined.replace("U.K.", "Ukraine"), by_id["431"]["final_en"], "en")[1]

    # 1. koroy (корой): instrumental inflection matches; unrelated words with кор prefix do not.
    assert score_language("Поверхность покрыта корой толщиной около 70 км", by_id["1827"]["first_ru"], "ru")[0]
    assert score_language(
        "Поверхность покрыта корой толщиной 70 км на видимой стороне и 100 км на обратной стороне.",
        by_id["1827"]["final_ru"], "ru",
    )[0]
    assert not score_language(
        "Короткий слой толщиной 70 км на видимой стороне и 100 км на обратной стороне.",
        by_id["1827"]["final_ru"], "ru",
    )[0]

    # 2. игр(?:...ах...): plural cases (Играх, Игр, Играм) match; unrelated stems (игрушка, играть) fail.
    assert score_language(
        "Он не мог принять лекарство от боли, поскольку препараты запрещены на Играх.",
        by_id["1697"]["final_ru"], "ru",
    )[0]
    assert score_language(
        "Он не мог принять лекарство от боли, поскольку препараты запрещены во время Игр.",
        by_id["1697"]["final_ru"], "ru",
    )[0]
    assert not score_language(
        "Он не мог принять лекарство от боли, поскольку препараты запрещены игрушкой.",
        by_id["1697"]["final_ru"], "ru",
    )[0]

    # 3. 1920's and '20s / '20's variants match; wrong centuries fail.
    for variant in (
        "During the 1920's, pacifism and isolation prevailed among most citizens and nations.",
        "During the 1920\u2019s, pacifism and isolation prevailed among most citizens and nations.",
        "In the '20s, pacifism and isolation prevailed among most citizens and nations.",
        "In the '20's, pacifism and isolation prevailed among most citizens and nations.",
    ):
        assert score_language(variant, by_id["1988"]["first_en"], "en")[0], variant
        assert score_language(variant, by_id["1988"]["final_en"], "en")[0], variant
    assert not score_language(
        "During the 1820s, pacifism and isolation prevailed among most citizens and nations.",
        by_id["1988"]["final_en"], "en",
    )[0]

    # 4. Во первых (space or en-dash instead of hyphen) matches.
    for variant in (
        "Во первых, большинство наездников носят сапоги с каблуком и узкой подошвой.",
        "Во\u2013первых, большинство наездников носят сапоги с каблуком и узкой подошвой.",
    ):
        assert score_language(variant, by_id["1866"]["first_ru"], "ru")[0], variant
        assert score_language(variant, by_id["1866"]["final_ru"], "ru")[0], variant

    # 5. Firefighters (single plural word) passes both first_en and final_en; bare fire still fails.
    assert score_language("Firefighters eventually extinguished the fire at 23:35.", by_id["1748"]["first_en"], "en")[0]
    assert score_language("Firefighters eventually extinguished the fire at 23:35.", by_id["1748"]["final_en"], "en")[0]
    assert score_language("Firefighters put out the blaze at 11:35 pm.", by_id["1748"]["final_en"], "en")[0]
    assert not score_language("The fire was extinguished at 23:35.", by_id["1748"]["final_en"], "en")[0]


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


def _sample_trial() -> dict[str, object]:
    return {
        "speech_onset_ms": 500.0, "connect_ms": 40.0, "raf_ms": [6.0, 7.0],
        "first_correct_after_onset_ms": 600.0, "first_any_after_onset_ms": 600.0,
        "final_correct_after_speech_end_ms": 400.0, "final_any_after_speech_end_ms": 400.0,
        "first_en": True, "first_ru": True, "first_both": True,
        "final_en": True, "final_ru": True, "final_both": True,
        "final_delivered": True, "dom_verified": True,
    }


def _sample_report(results: list[dict[str, object]]) -> dict[str, object]:
    ds = load_manifest(MANIFEST_PATH)["dataset"]
    return {
        "schema_version": 1,
        "mode": "live",
        "generated_at_utc": "2026-11-29T00:00:00+00:00",
        "clips_count": 1,
        "repeats": 1,
        "trailing_silence_ms": 500,
        "dataset": {k: ds[k] for k in ("name", "config", "split", "revision", "license", "citation")},
        "results": results,
    }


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
        'INFO: translator {"audio_bytes":192000,"event":"session_close","final_reused":0,"final_started":1,"final_succeeded":1,"interim_started":1,"interim_succeeded":1,"outcome":"completed","retries":0,"session_id":"s1"}',
    ):
        assert log.ingest(line)
    sess = log.wait_closed(set(), timeout_s=1.0)
    assert sess is not None
    agg = aggregate_config("openai_ws", [_sample_trial()], [sess])
    assert agg["diagnostics"]["first_stt_ms"]["p50_ms"] == 830.0
    assert agg["diagnostics"]["final_reused"] == 0
    assert agg["usage"]["sessions_captured"] == 1 and agg["usage"]["sessions_uncaptured"] == 0
    assert agg["usage"]["stt_reported_per_audio_min"] == {
        "audio_ms": 50_000.0, "input_tokens": None, "output_tokens": None
    }
    assert agg["usage"]["input_tokens_per_audio_min"] == pytest.approx(2240.0)
    assert agg["usage"]["cached_tokens_per_audio_min"] == pytest.approx(1280.0)
    assert agg["usage"]["billing"]["usd_estimated"] is None
    assert any("warmup" in x.lower() for x in agg["usage"]["billing"]["unknown"])


def test_unclosed_and_missing_sessions_excluded_consistently_from_usage_denominator():
    log = DiagnosticsLog()
    # Session 1: properly closed with 6.0 s of PCM (192,000 B) and 100 in / 40 out tokens.
    for line in (
        'INFO: translator {"event":"transcription_usage","audio_ms":6000,"session_id":"s1"}',
        'INFO: translator {"cached_tokens":20,"event":"provider_usage","input_tokens":100,"kind":"final","model":"gpt-6-luna","output_tokens":40,"session_id":"s1"}',
        'INFO: translator {"event":"translation_succeeded","kind":"final","queue_ms":4,"session_id":"s1","translation_ms":150}',
        'INFO: translator {"audio_bytes":192000,"event":"session_close","final_reused":0,"final_started":1,"final_succeeded":1,"outcome":"completed","retries":0,"session_id":"s1"}',
    ):
        assert log.ingest(line)
    s1 = log.wait_closed(set(), timeout_s=0.5)

    # Session 2: emitted massive provider_usage + stt_usage but NEVER emitted session_close.
    prev = log.known_ids()
    for line in (
        'INFO: translator {"event":"transcription_usage","audio_ms":9000,"session_id":"s2"}',
        'INFO: translator {"cached_tokens":500,"event":"provider_usage","input_tokens":9000,"kind":"interim","model":"gpt-6-luna","output_tokens":3000,"session_id":"s2"}',
        'INFO: translator {"event":"session_error","error_code":"openai_timeout","session_id":"s2"}',
    ):
        assert log.ingest(line)
    s2 = log.wait_closed(prev, timeout_s=0.05)
    assert s1 is not None and s1["closed"]
    assert s2 is not None and not s2["closed"]

    # Trial 3 had no server session captured at all (missing).
    agg = aggregate_config("openai_http", [_sample_trial(), _sample_trial(), _sample_trial()], [s1, s2])
    u = agg["usage"]
    assert u["sessions_expected"] == 3
    assert u["sessions_captured"] == 1
    assert u["sessions_unclosed"] == 1
    assert u["sessions_missing"] == 1
    assert u["sessions_uncaptured"] == 2
    assert u["excluded_unclosed_usage_events"] == 1
    assert u["excluded_unclosed_stt_usage_items"] == 1
    # Both numerator (tokens, stt_usage) and denominator (audio_seconds) come only from closed s1.
    assert u["audio_seconds"] == 6.0
    assert u["input_tokens"] == 100
    assert u["output_tokens"] == 40
    assert u["cached_tokens"] == 20
    assert u["input_tokens_per_audio_min"] == pytest.approx(1000.0)
    assert u["stt_usage_items"] == 1
    assert u["stt_reported_per_audio_min"]["audio_ms"] == pytest.approx(60_000.0)
    assert agg["diagnostics"]["outcomes"] == {"completed": 1, "unclosed": 1, "missing": 1}
    assert any("2/3 trial session(s) were not captured as closed" in note for note in u["billing"]["unknown"])

    md = render_markdown(_sample_report([agg]))
    assert "6.0s (1/3), 2 uncaptured" in md
    assert "**Uncaptured sessions:**" in md
    assert "1 unclosed, 1 missing" in md


def test_final_reused_tracked_separately_without_synthetic_zero_ms_and_missing_metadata_documented():
    log = DiagnosticsLog()
    # Session 1: interim ran (160ms), final reused from interim -> no final translation_succeeded, final_reused=1.
    for line in (
        'INFO: translator {"cached_tokens":64,"event":"provider_usage","input_tokens":100,"kind":"interim","model":"gpt-6-luna","output_tokens":30,"session_id":"r1"}',
        'INFO: translator {"event":"translation_succeeded","kind":"interim","queue_ms":5,"session_id":"r1","translation_ms":160}',
        'INFO: translator {"event":"translation_reused","kind":"final","session_id":"r1"}',
        'INFO: translator {"audio_bytes":192000,"event":"session_close","final_reused":1,"final_started":0,"final_succeeded":0,"interim_started":1,"interim_succeeded":1,"outcome":"completed","retries":0,"session_id":"r1"}',
    ):
        assert log.ingest(line)
    r1 = log.wait_closed(set(), timeout_s=0.5)
    assert r1 is not None

    agg_reused_only = aggregate_config("openai_ws", [_sample_trial()], [r1])
    assert agg_reused_only["diagnostics"]["translation_ms_final"]["n"] == 0
    assert agg_reused_only["diagnostics"]["translation_ms_final"]["p50_ms"] is None
    assert agg_reused_only["diagnostics"]["final_reused"] == 1
    assert agg_reused_only["usage"]["started"] == 1
    assert agg_reused_only["usage"]["succeeded"] == 1
    assert agg_reused_only["usage"]["final_reused"] == 1
    md = render_markdown(_sample_report([agg_reused_only]))
    assert "| Final Reused |" in md
    assert "p50=160ms / p95=160ms (1/1) ; n/a (0/0)" in md
    assert "p50=0ms" not in md

    # Add a second session with a real final provider call (140ms) and verify p50 is not pulled toward 0.
    prev = log.known_ids()
    for line in (
        'INFO: translator {"cached_tokens":64,"event":"provider_usage","input_tokens":110,"kind":"final","model":"gpt-6-luna","output_tokens":35,"session_id":"r2"}',
        'INFO: translator {"event":"translation_succeeded","kind":"final","queue_ms":3,"session_id":"r2","translation_ms":140}',
        'INFO: translator {"audio_bytes":192000,"event":"session_close","final_reused":0,"final_started":1,"final_succeeded":1,"interim_started":0,"interim_succeeded":0,"outcome":"completed","retries":0,"session_id":"r2"}',
    ):
        assert log.ingest(line)
    r2 = log.wait_closed(prev, timeout_s=0.5)
    assert r2 is not None
    agg_mixed = aggregate_config("openai_ws", [_sample_trial(), _sample_trial()], [r1, r2])
    assert agg_mixed["diagnostics"]["translation_ms_final"]["n"] == 1
    assert agg_mixed["diagnostics"]["translation_ms_final"]["p50_ms"] == 140.0
    assert agg_mixed["usage"]["final_reused"] == 1
    assert agg_mixed["usage"]["succeeded"] == 2

    # Google session: output_tokens includes thoughts_token_count (36), cached_tokens absent (None),
    # and one succeeded final call emitted no provider_usage metadata.
    glog = DiagnosticsLog()
    for line in (
        'INFO: translator {"event":"provider_usage","input_tokens":96,"kind":"interim","model":"gemini-3.1-flash-lite","output_tokens":36,"session_id":"g1"}',
        'INFO: translator {"event":"translation_succeeded","kind":"interim","queue_ms":4,"session_id":"g1","translation_ms":120}',
        'INFO: translator {"event":"translation_succeeded","kind":"final","queue_ms":3,"session_id":"g1","translation_ms":180}',
        'INFO: translator {"audio_bytes":192000,"event":"session_close","final_reused":0,"final_started":1,"final_succeeded":1,"interim_started":1,"interim_succeeded":1,"outcome":"completed","retries":0,"session_id":"g1"}',
    ):
        assert glog.ingest(line)
    g1 = glog.wait_closed(set(), timeout_s=0.5)
    assert g1 is not None
    g_agg = aggregate_config("google", [_sample_trial()], [g1])
    assert g_agg["usage"]["output_tokens"] == 36
    assert g_agg["usage"]["cached_tokens"] is None
    assert g_agg["usage"]["by_model_kind"]["gemini-3.1-flash-lite:interim"]["cached_tokens"] is None
    assert g_agg["usage"]["missing_metadata"]["provider_usage_missing_for_succeeded_calls"] == 1
    assert any("thoughts_token_count" in note for note in g_agg["usage"]["billing"]["unknown"])
    assert any("1/2 succeeded translation call(s) emitted no provider_usage" in note for note in g_agg["usage"]["billing"]["unknown"])


def test_preview_replaced_before_animation_frame_is_excluded_from_display_latency():
    clip = load_manifest()["clips"][0]
    raw = {"captions": [{
        "kind": "interim", "en": clip["reference_en"], "ru": clip["reference_ru"],
        "displayed_ms": 300, "raf_ms": 9, "dom_ok": False,
    }]}
    trial = evaluate_trial(clip, {"speech_onset_s": 0.1, "speech_end_s": 0.8, "duration_s": 1}, raw, None, 1)
    assert not trial["dom_verified"] and not trial["first_both"]
    assert trial["first_correct_after_onset_ms"] is None

    # A failed final row must not be masked by an earlier visible interim.
    raw2 = {"captions": [
        {"kind": "interim", "en": clip["reference_en"], "ru": clip["reference_ru"], "displayed_ms": 200, "raf_ms": 16, "dom_ok": True},
        {"kind": "final", "en": clip["reference_en"], "ru": clip["reference_ru"], "displayed_ms": 900, "raf_ms": 16, "dom_ok": False},
    ]}
    trial2 = evaluate_trial(clip, {"speech_onset_s": 0.1, "speech_end_s": 0.8, "duration_s": 1}, raw2, None, 1)
    assert trial2["first_both"] and not trial2["final_delivered"] and not trial2["dom_verified"]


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


def test_fetch_fleurs_reuses_verified_clips_and_fetches_only_needed_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    wav_a = tmp_path / "seed_a.wav"
    wav_b = tmp_path / "seed_b.wav"
    _write_wav(wav_a, [0.1] * 800)
    _write_wav(wav_b, [0.2] * 800)
    raw_a, raw_b = wav_a.read_bytes(), wav_b.read_bytes()
    sha_a, sha_b = sha256_file(wav_a), sha256_file(wav_b)

    manifest = {
        "dataset": {
            "name": "google/fleurs",
            "config": "cs_cz",
            "split": "test+train",
            "revision": "0" * 40,
            "audio_archive_url": "https://example.invalid/test.tar.gz",
            "splits": {
                "test": {"audio_archive_url": "https://example.invalid/test.tar.gz"},
                "train": {"audio_archive_url": "https://example.invalid/train.tar.gz"},
            },
        },
        "clips": [
            {"id": "1", "split": "test", "file": "a.wav", "sha256": sha_a},
            {"id": "2", "split": "train", "file": "b.wav", "sha256": sha_b},
        ],
    }

    dest = tmp_path / "samples"
    dest.mkdir()
    # Pre-seed verified clip from split="test"; fetch_fleurs must reuse it without opening test.tar.gz.
    (dest / "a.wav").write_bytes(raw_a)

    train_buf = io.BytesIO()
    with tarfile.open(fileobj=train_buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("train/b.wav")
        info.size = len(raw_b)
        tar.addfile(info, io.BytesIO(raw_b))
    train_bytes = train_buf.getvalue()

    requested_urls: list[str] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.close()

    def _fake_urlopen(req, timeout=None):
        requested_urls.append(req.full_url)
        assert req.full_url == "https://example.invalid/train.tar.gz"
        return _FakeResp(train_bytes)

    monkeypatch.setattr("benchmarks.bench.urllib.request.urlopen", _fake_urlopen)
    got = fetch_fleurs(dest, manifest)
    assert got == ["b.wav"]
    assert requested_urls == ["https://example.invalid/train.tar.gz"]
    ok, bad = verify_samples_dir(dest, manifest)
    assert ok == ["a.wav", "b.wav"] and bad == []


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
        assert cfg["usage"]["output_tokens"] > 0
        assert cfg["usage"]["sessions_captured"] == 1
        assert cfg["usage"]["sessions_uncaptured"] == 0
        assert cfg["usage"]["final_reused"] == 0
        assert cfg["usage"]["billing"]["usd_estimated"] is None
        if cfg["config"] == "google":
            assert cfg["usage"]["cached_tokens"] is None

    serialized = json.dumps(report, ensure_ascii=False) + "\n" + render_markdown(report)
    for leaked in ("The crust is", "Кора имеет", "Kůra je silná", "offline-smoke-fixture"):
        assert leaked not in serialized


_FAKE_WS_INIT_SCRIPT = """
(() => {
  "use strict";
  class FakeWS extends EventTarget {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSING = 2;
    static CLOSED = 3;
    constructor(url) {
      super();
      this.url = url;
      this.readyState = FakeWS.CONNECTING;
      this.bufferedAmount = 0;
      window.__TEST_WS__ = this;
      queueMicrotask(() => {
        this.readyState = FakeWS.OPEN;
        this.dispatchEvent(new Event("open"));
        this.emit({ type: "ready" });
      });
    }
    send(data) {
      if (typeof data === "string" && data.includes('"stop"')) {
        if (window.__TEST_AUTO_END__) this.emit({ type: "ended" });
      }
    }
    close(code = 1000) {
      if (this.readyState === FakeWS.CLOSED) return;
      this.readyState = FakeWS.CLOSED;
      this.dispatchEvent(new CloseEvent("close", { code }));
    }
    emit(obj) {
      if (this.readyState !== FakeWS.OPEN) return;
      this.dispatchEvent(new MessageEvent("message", { data: JSON.stringify(obj) }));
      if (obj && obj.type === "ended") this.close(1000);
    }
  }
  window.WebSocket = FakeWS;
})();
"""


async def _run_scripted_browser_case(browser, base_url: str, script_fn: str) -> dict[str, object]:
    context = await browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        page = await context.new_page()
        # Install FakeWS BEFORE harness.js so harness.js wraps FakeWS cleanly.
        await page.add_init_script(script=_FAKE_WS_INIT_SCRIPT + HARNESS_PATH.read_text())
        await page.goto(f"{base_url}/", wait_until="load", timeout=15_000)
        pcm_b64 = base64.b64encode(bytes(FRAME_BYTES * 20)).decode("ascii")
        return await page.evaluate(
            script_fn,
            {"pcmBase64": pcm_b64, "frameBytes": FRAME_BYTES, "bps": BYTES_PER_SEC, "timeoutMs": 10_000},
        )
    finally:
        await context.close()


def test_chromium_regressions_visibility_clipping_timing_and_first_frame_replacement():
    playwright_async = pytest.importorskip("playwright.async_api")
    clip = load_manifest(MANIFEST_PATH)["clips"][0]
    bounds = {"speech_onset_s": 0.1, "speech_end_s": 0.8, "duration_s": 1.0}

    async def _run_all() -> None:
        with LocalServer("google", smoke=True) as srv:
            async with playwright_async.async_playwright() as pw:
                browser = await _launch_chromium(pw)
                try:
                    # 1. Hidden or occluded Russian language must never be credited (control & wrapped long caption pass).
                    long_clip = next(c for c in load_manifest(MANIFEST_PATH)["clips"] if c["id"] == "431")
                    for mode, target_clip, setup_js, expect_ok in (
                        ("control_visible", clip, "", True),
                        ("wrapped_trailing_space", clip, "document.body.style.fontFamily = 'DejaVu Sans, sans-serif';", True),
                        ("control_long_multiline", long_clip, "", True),
                        ("display_none_ru", clip, "const s = document.createElement('style'); s.textContent = '#live-ru, .result-ru { display: none !important; }'; document.head.append(s);", False),
                        ("visibility_hidden_ru", clip, "const s = document.createElement('style'); s.textContent = '#live-ru, .result-ru { visibility: hidden !important; }'; document.head.append(s);", False),
                        ("opacity_zero_ru", clip, "const s = document.createElement('style'); s.textContent = '#live-ru, .result-ru { opacity: 0 !important; }'; document.head.append(s);", False),
                        ("transparent_color_ru", clip, "const s = document.createElement('style'); s.textContent = '#live-ru, .result-ru { color: transparent !important; }'; document.head.append(s);", False),
                        ("clip_path_hidden_ru", clip, "const s = document.createElement('style'); s.textContent = '#live-ru, .result-ru { clip-path: inset(100%) !important; }'; document.head.append(s);", False),
                        ("occluded_overlay_ru", clip, "const o = document.createElement('div'); o.style.cssText = 'position:fixed;inset:0 0 0 50%;background:#000;z-index:9999;'; document.body.append(o);", False),
                    ):
                        en_txt = json.dumps(target_clip["reference_en"])
                        ru_txt = json.dumps(target_clip["reference_ru"])
                        raw = await _run_scripted_browser_case(
                            browser,
                            srv.base_url,
                            f"""async (args) => {{
                                {setup_js}
                                const runPromise = window.__BENCH_RUN__(args);
                                await new Promise(r => setTimeout(r, 30));
                                window.__TEST_WS__.emit({{ type: "interim", en: {en_txt}, ru: {ru_txt} }});
                                await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                                window.__TEST_WS__.emit({{ type: "final", en: {en_txt}, ru: {ru_txt} }});
                                await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                                window.__TEST_WS__.emit({{ type: "ended" }});
                                return await runPromise;
                            }}""",
                        )
                        caps = raw["captions"]
                        assert len(caps) == 2, mode
                        assert [c["dom_ok"] for c in caps] == [expect_ok, expect_ok], mode
                        trial = evaluate_trial(target_clip, bounds, raw, None, 1)
                        assert trial["dom_verified"] is expect_ok, mode
                        assert trial["first_both"] is expect_ok, mode
                        assert trial["final_both"] is expect_ok, mode

                    # 2. Clipped below #history-scroll and scrolled above #history-scroll rows must fail.
                    en_txt = json.dumps(clip["reference_en"])
                    ru_txt = json.dumps(clip["reference_ru"])
                    clipped_below = await _run_scripted_browser_case(
                        browser,
                        srv.base_url,
                        f"""async (args) => {{
                            const s = document.createElement('style');
                            s.textContent = '#history-scroll {{ max-height: 22px !important; overflow: hidden !important; }}';
                            document.head.append(s);
                            const runPromise = window.__BENCH_RUN__(args);
                            await new Promise(r => setTimeout(r, 30));
                            window.__TEST_WS__.emit({{ type: "final", en: {en_txt}, ru: {ru_txt} }});
                            await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                            const row = document.getElementById("history").firstElementChild;
                            const rawCheckVis = row.checkVisibility();
                            window.__TEST_WS__.emit({{ type: "ended" }});
                            const res = await runPromise;
                            return {{ res, rawCheckVis }};
                        }}""",
                    )
                    assert clipped_below["rawCheckVis"] is True
                    assert clipped_below["res"]["captions"][0]["dom_ok"] is False
                    trial_below = evaluate_trial(clip, bounds, clipped_below["res"], None, 1)
                    assert not trial_below["final_delivered"] and not trial_below["dom_verified"]

                    scrolled_off = await _run_scripted_browser_case(
                        browser,
                        srv.base_url,
                        f"""async (args) => {{
                            const runPromise = window.__BENCH_RUN__(args);
                            await new Promise(r => setTimeout(r, 30));
                            const hist = document.getElementById("history");
                            for (let i = 0; i < 20; i++) {{
                                const filler = document.createElement("article");
                                filler.className = "result";
                                filler.style.height = "120px";
                                filler.textContent = "older row " + i;
                                hist.append(filler);
                            }}
                            const follow = document.getElementById("follow-latest");
                            follow.checked = false;
                            follow.dispatchEvent(new Event("change"));
                            const scroller = document.getElementById("history-scroll");
                            scroller.scrollTop = scroller.scrollHeight;
                            window.__TEST_WS__.emit({{ type: "final", en: {en_txt}, ru: {ru_txt} }});
                            await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                            window.__TEST_WS__.emit({{ type: "ended" }});
                            return await runPromise;
                        }}""",
                    )
                    assert scrolled_off["captions"][0]["dom_ok"] is False
                    trial_off = evaluate_trial(clip, bounds, scrolled_off, None, 1)
                    assert not trial_off["final_delivered"] and not trial_off["dom_verified"]

                    # 3. Nested rAF timing (conservative upper bound recorded on frame 2, strictly after frame 1)
                    #    and first-frame replacement:
                    #    - A replaced BEFORE frame 1 -> dom_ok=False
                    #    - B visible at frame 1 -> dom_ok=True, displayed_ms recorded at frame 2 (>= frame 1)
                    #    - C visible at frame 1, then cleared/replaced by final D BEFORE frame 2 -> BOTH C and D dom_ok=True!
                    timing_and_replace = await _run_scripted_browser_case(
                        browser,
                        srv.base_url,
                        """async (args) => {
                            const runPromise = window.__BENCH_RUN__(args);
                            await new Promise(r => setTimeout(r, 30));

                            // (a) A replaced synchronously before frame 1 by B; capture frame 1 and frame 2 timestamps.
                            window.__TEST_WS__.emit({ type: "interim", en: "Interim A", ru: "Промежуточный А" });
                            const beforeB = performance.now();
                            window.__TEST_WS__.emit({ type: "interim", en: "Interim B", ru: "Промежуточный Б" });
                            const afterB = performance.now();
                            const frameProbe = await new Promise((resolve) => {
                                requestAnimationFrame(() => {
                                    const tRaf1 = performance.now();
                                    requestAnimationFrame(() => {
                                        resolve({ tRaf1, tRaf2: performance.now() });
                                    });
                                });
                            });

                            // Queue D first on frame 2. C is painted on frame 1 and the
                            // benchmark records C's timestamp after D replaces it.
                            const replaceAtFrame2 = new Promise((resolve) => {
                                requestAnimationFrame(() => {
                                    requestAnimationFrame(() => {
                                        window.__TEST_WS__.emit({ type: "final", en: "Final D", ru: "Финал Д" });
                                        resolve(document.getElementById("live-en").textContent === "");
                                    });
                                });
                            });
                            window.__TEST_WS__.emit({ type: "interim", en: "Interim C", ru: "Промежуточный В" });
                            const clearedBeforeFrame2 = await replaceAtFrame2;
                            await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                            window.__TEST_WS__.emit({ type: "ended" });
                            const res = await runPromise;
                            return { res, beforeB, afterB, frameProbe, clearedBeforeFrame2 };
                        }""",
                    )
                    assert timing_and_replace["clearedBeforeFrame2"] is True
                    caps = timing_and_replace["res"]["captions"]
                    by_en = {c["en"]: c for c in caps}
                    assert set(by_en) == {"Interim A", "Interim B", "Interim C", "Final D"}
                    # A was replaced before frame 1 -> excluded.
                    assert by_en["Interim A"]["dom_ok"] is False
                    # B was visible at frame 1 -> included, and timestamp was recorded in frame 2 (not frame 1).
                    assert by_en["Interim B"]["dom_ok"] is True
                    dt_raf1 = timing_and_replace["frameProbe"]["tRaf1"] - timing_and_replace["afterB"]
                    dt_raf2 = timing_and_replace["frameProbe"]["tRaf2"] - timing_and_replace["beforeB"]
                    assert by_en["Interim B"]["raf_ms"] > dt_raf1
                    assert by_en["Interim B"]["raf_ms"] <= dt_raf2 + 0.1
                    # C was visible at frame 1 and replaced ONLY before frame 2 -> MUST stay dom_ok=True!
                    assert by_en["Interim C"]["dom_ok"] is True
                    assert by_en["Final D"]["dom_ok"] is True
                    assert by_en["Interim C"]["displayed_ms"] < by_en["Final D"]["displayed_ms"]
                finally:
                    await browser.close()

    asyncio.run(_run_all())
