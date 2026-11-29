# CLAUDE.md

See `AGENTS.md` for the complete repository guidance.

Browser Web Speech sends Czech text to `/ws/transcript`. The microphone backup
sends PCM16/16 kHz to `/ws/audio`. The deployment selects Gemini or OpenAI.
The UI receives English and Russian together in one validated result.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env  # set GEMINI_API_KEY and APP_PASSWORD
pytest
python -m compileall app tests
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Important invariants: validate auth and Origin before accepting the WebSocket;
never expose the Google key; coalesce/cancel interims but never drop finals;
emit EN and RU together; loop over SDK `receive()` because it ends after each
turn; use `textContent` in the UI; close all async tasks on Stop/disconnect.
