# Audio + GPS Async Pipeline — VS Code Setup Guide

## What's in here

```
audio-gps-pipeline/
├── main.py                        # entry point
├── requirements.txt
├── .env.example                   # copy to .env
├── pytest.ini
├── app/
│   ├── config.py                  # all tunables (latency budget, model sizes, S3 config)
│   ├── orchestrator.py            # wires everything together, enforces latency budget
│   ├── core/
│   │   ├── audio_capture.py       # real mic input, threaded (PortAudio thread -> asyncio)
│   │   ├── gps_stream.py          # simulated GPS, async generator
│   │   └── s3_uploader.py         # boto3 upload, runs in executor
│   ├── pipeline/
│   │   ├── stt.py                 # local Whisper (faster-whisper)
│   │   ├── schema.py              # pydantic models = "validated JSON schemas"
│   │   ├── langgraph_engine.py    # LangGraph: parse -> validate -> retry/fallback
│   │   ├── fallback.py            # on-device rule-based parser
│   │   └── semantic_cache.py      # embedding-based cache to skip repeat LLM calls
│   └── security/
│       └── integrity.py           # SHA-256 hashing of every outgoing event
└── tests/
    └── test_pipeline.py           # runs offline, no mic/AWS needed
```

## Step 1 — Open in VS Code

1. Unzip and open the `audio-gps-pipeline` folder in VS Code (`File > Open Folder`).
2. Install the **Python extension** (ms-python.python) if you don't have it.

## Step 2 — Create a virtual environment

Open the VS Code integrated terminal (`` Ctrl+` ``):

```bash
python3 -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
```

VS Code should prompt "Select this interpreter for the workspace" — click yes,
or set it manually via `Ctrl+Shift+P` → "Python: Select Interpreter" → `.venv`.

## Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

Notes:
- `faster-whisper` will download the `small` model (~500MB) on first run.
- `sounddevice` needs PortAudio. On macOS: `brew install portaudio` first.
  On Ubuntu/Debian: `sudo apt install portaudio19-dev` first.
- `sentence-transformers` will download `all-MiniLM-L6-v2` (~90MB) on first run.

## Step 4 — Configure environment

```bash
cp .env.example .env
```

Edit `.env`:
- Leave `OPENAI_API_KEY` blank to use the built-in offline heuristic parser
  (works out of the box, no cost). Set it if you want real LLM-based parsing
  via `langchain-openai` (add that package to requirements.txt if you do).
- Set `S3_BUCKET` to the free-tier bucket you create in Step 5.
- Set `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`, or run `aws configure`
  instead and leave these blank (boto3 will pick up your AWS CLI credentials).

## Step 5 — Create your S3 bucket (AWS free tier)

1. AWS Console → S3 → **Create bucket**.
2. Name it something globally unique, e.g. `your-name-pipeline-events`.
3. Region: match `AWS_REGION` in `.env` (default `ap-south-1` / Mumbai).
4. Block all public access (leave defaults) — this pipeline only writes,
   nothing needs to be public.
5. IAM: create a user (or use an existing one) with a policy scoped to just
   this bucket:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["s3:PutObject"],
    "Resource": "arn:aws:s3:::your-name-pipeline-events/*"
  }]
}
```

Copy that user's access key/secret into `.env`.

## Step 6 — Run the tests first (no mic/AWS needed)

```bash
pytest -v
```

This exercises the LangGraph routing, the offline fallback parser, and the
SHA-256 integrity layer — the parts of "the pipeline" that don't depend on
hardware, so you always have a green baseline before touching audio.

## Step 7 — Run the real pipeline

```bash
python main.py
```

Speak into your microphone. You'll see log lines like:

```
[a1b2c3d4] 'turn left at the light' -> navigation (llm, 187.4ms)
```

- Simulated GPS points update in the background and get attached to
  whichever utterance is being parsed at that moment.
- If an utterance's total processing time exceeds `MAX_LATENCY_MS` (400ms,
  set in `app/config.py`), it's logged as a `WARNING` instead of `INFO` —
  that's your latency budget enforcement point.
- Every event is hashed (SHA-256) and pushed to S3 in the background so a
  slow upload never adds to the latency you're measuring.

Stop with `Ctrl+C`.

## Step 8 — Verify in S3

AWS Console → your bucket → you should see JSON objects under
`pipeline-events/<event_id>.json`, each containing the parsed utterance,
its source (`llm` / `cache` / `on_device_fallback`), and its `sha256`.

## Where to go from here

- **Real LLM parsing**: add `langchain-openai` to `requirements.txt`, set
  `OPENAI_API_KEY` in `.env` — `langgraph_engine.py` already branches to
  use it automatically.
- **Real GPS**: replace `app/core/gps_stream.py`'s random-walk generator
  with an NMEA/serial reader or a phone location bridge; keep the same
  `async def stream()` interface and nothing downstream changes.
- **Latency instrumentation**: swap the `logger.warning` in
  `orchestrator.py` for a real metrics emitter (CloudWatch, Prometheus)
  if you want dashboards instead of log lines.
- **Load testing**: write a script that feeds pre-recorded audio files
  through `Transcriber` + `parse_conversation` in a loop to measure p50/p95
  latency without needing to talk into a mic for an hour.
