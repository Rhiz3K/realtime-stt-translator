"""Opt-in live check that Google VERBATIM finalizes two distinct Czech turns."""

import argparse
import asyncio
import os
from pathlib import Path

from google import genai
from google.genai import types

from app.google_audio import (
    AUDIO_MIME_TYPE,
    TRANSCRIBE_MODEL,
    live_transcription_config,
    transcript_from_message,
)
from benchmarks.bench import (
    BYTES_PER_SEC,
    FRAME_BYTES,
    load_manifest,
    prepare_wav,
    sha256_file,
)


# The first speaker describes shopping in Morocco. The second describes a fire.
CLIP_IDS = ("1945", "1748")


def anchors(text: str) -> tuple[bool, bool]:
    text = text.casefold()
    return (
        any(word in text for word in ("casablan", "kasablan", "marok")),
        any(word in text for word in ("hasič", "záchran", "oheň", "uhas", "požár")),
    )


async def check_session(session, recordings: list[bytes]) -> str:
    observed = []
    generations = 0
    progress = asyncio.Event()

    async def receive():
        nonlocal generations
        while True:
            received = False
            async for message in session.receive():
                received = True
                event = transcript_from_message(message)
                if event is not None and event[0] == "final":
                    observed.append(anchors(event[1]))
                if getattr(
                    getattr(message, "server_content", None),
                    "generation_complete",
                    False,
                ):
                    generations += 1
                progress.set()
            if not received:
                raise RuntimeError(
                    "Google ended the session before both turns finished"
                )

    async with asyncio.TaskGroup() as tasks:
        reader = tasks.create_task(receive())
        try:
            for turn, pcm in enumerate(recordings, 1):
                await session.send_realtime_input(activity_start=types.ActivityStart())
                for start in range(0, len(pcm), FRAME_BYTES):
                    frame = pcm[start : start + FRAME_BYTES]
                    await session.send_realtime_input(
                        audio=types.Blob(data=frame, mime_type=AUDIO_MIME_TYPE)
                    )
                    await asyncio.sleep(len(frame) / BYTES_PER_SEC)
                await session.send_realtime_input(activity_end=types.ActivityEnd())
                while len(observed) < turn or generations < turn:
                    await progress.wait()
                    progress.clear()
        finally:
            reader.cancel()
    if observed == [(True, False), (False, True)]:
        return "passed"
    if len(observed) >= 2 and observed[0][0] and all(observed[1]):
        return "first_turn_repeated"
    return "inconclusive"


async def live(samples_dir: Path) -> str:
    clips = {clip["id"]: clip for clip in load_manifest()["clips"]}
    recordings = []
    for key in CLIP_IDS:
        clip = clips[key]
        path = samples_dir / clip["file"]
        if sha256_file(path) != clip["sha256"]:
            raise ValueError("The reference recording did not match its pinned hash")
        pcm, _ = prepare_wav(path, trailing_silence_ms=0)
        recordings.append(pcm)
    async with (
        asyncio.timeout(60),
        genai.Client(api_key=os.environ["GEMINI_API_KEY"]).aio as client,
    ):
        async with client.live.connect(
            model=TRANSCRIBE_MODEL, config=live_transcription_config()
        ) as session:
            return await check_session(session, recordings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", required=True, type=Path)
    args = parser.parse_args()
    if not os.environ.get("GEMINI_API_KEY"):
        parser.exit(2, "Set GEMINI_API_KEY to run this live two-turn check.\n")
    try:
        verdict = asyncio.run(live(args.samples_dir))
    except Exception as exc:
        # Provider exceptions can contain response text. Keep this report content-free.
        parser.exit(1, f"Live two-turn check did not finish ({type(exc).__name__}).\n")
    print(f"Google two-turn check: {verdict}")
    raise SystemExit(0 if verdict == "passed" else 1)
