# Inspectra AI: Multimodal Field Inspection and Incident Intelligence

A voice-and-text inspection copilot. Upload a walkthrough video, PDFs and a telemetry CSV; ask
questions; get answers that cite the evidence; confirm findings; generate a report where every
statement shows where it came from (`observed`, `ml_signal`, `llm_interpretation`,
`human_confirmed`).

* A classical **ML model** decides the intent (not the LLM).
* **Retrieval** finds evidence: documents, transcripts, video frames and telemetry statistics.
* The **LLM** only writes language from numbered evidence, and its answers are validated.
* The **inspector** confirms every finding.

![How it works: set up, ingest, ask, report](docs/architecture.svg)

All demo data is **synthetic**. Hosted AI services (Gemini, Groq) only ever see synthetic data.

Documents: [Architecture](docs/ARCHITECTURE.md) ·
[Models, data, licences, hardware](docs/MODELS_AND_DATA.md) ·
[Evaluation and Testing Report](docs/EVALUATION_REPORT.md) ·
[Demo script](docs/DEMO_SCRIPT.md) · [Submission checklist](docs/SUBMISSION.md)

## 1. What you need

* **Git** and **Docker Desktop** (or Docker Engine with the Compose plugin), running. Nothing else is
  installed on your machine: Python, FFmpeg and all packages are inside the containers.
* About **10 GB of free disk** and **4 GB of memory** for Docker. No GPU.
* Two free API keys: **Gemini** (https://aistudio.google.com/apikey) and **Groq**
  (https://console.groq.com/keys).
* A Chromium-based browser (Chrome or Edge) for voice.
* These ports free on your machine: 8501, 8000, 3000, 5433, 3478.

## 2. Run the demo: from clone to a working app

Run these in order. The commands are the same in PowerShell, macOS and Linux terminals.

**Step 1. Get the code**

```
git clone https://github.com/NIHAR-SRIVASTAVA19/inspectra-ai.git
cd inspectra-ai
```

**Step 2. Add your two keys**

```
cp .env.example .env
```

Open `.env` in any editor and fill in `GEMINI_API_KEY=` and `GROQ_API_KEY=`. Leave the rest as it is.

**Step 3. Build the image** (once; about 5 to 20 minutes, depending on your connection)

```
docker compose build
```

This installs the exact, tested package versions and trains the intent classifier.

**Step 4. Download the local models** (once; about 440 MB)

```
docker compose run --rm --no-deps api python scripts/download_models.py
```

This saves the Piper voice and the speech-emotion model in `models/`. If it is interrupted, run it
again: finished files are kept.

**Step 5. Start everything**

```
docker compose up -d --wait
```

It returns when the API is healthy. The database tables are created automatically.

**Step 6. Load the demo inspection** (about 5 to 10 minutes, because the free tier paces the video)

```
docker compose exec api python scripts/seed_demo.py
```

This creates asset **ASSET-012 (Server Rack R-12)**, starts an inspection, and uploads and processes
the synthetic manual, three past reports, telemetry CSV and 65 s video. It ends like this:

```
  processed telemetry_r12.csv
  processed R12_Cooling_Power_Environmental_Manual.pdf
  processed IR-2026-0214_Quarterly_Inspection.pdf
  processed IR-2026-0719_Incident_Inspection.pdf
  processed INC-2026-031_Humidity_Incident.pdf
  processed demo_r12.mp4
```

**Step 7. Open the app:** http://localhost:8501. Press **Open** next to "R-12 incident
inspection (demo)", then choose the **AI Copilot** tab. Ask
"What was the highest exhaust temperature and when did it happen?" The answer should say **41.9 °C at
10:50 UTC** and cite the telemetry analysis.

| Service | URL |
|---|---|
| App | http://localhost:8501 |
| API docs | http://localhost:8000/docs |
| Langfuse (traces) | http://localhost:3000 (login `admin@inspectra.local` / `inspectra-admin`, local dev only) |

**Stop and start again:** `docker compose stop`, then `docker compose up -d --wait`. Your data is kept.
`docker compose down -v` deletes the containers **and all inspection data**.

### If something goes wrong

| What you see | What to do |
|---|---|
| `port is already allocated` | another program uses one of the ports above; stop it and repeat step 5 |
| `.env not found` | step 2 was skipped |
| A file ends as `failed` with "free daily limit" | the Gemini free tier is used up for today; press **Retry** in the Evidence tab after it resets |
| A file ends as `failed` with another message | press **Retry** in the Evidence tab |
| Voice stays on "Connecting" | use Chrome or Edge on the same machine, and allow the microphone |
| Anything else | `docker compose logs api --tail 50` |

### How this path was tested

On 25/12/2026 these seven steps were run on Windows 11 with Docker Desktop, from a clean clone of this version, with no
`models/` folder and a new database.

| Step | Result |
|---|---|
| 3. Build | works; about 20 minutes with every package downloaded on a slow connection, 77 s with them cached |
| 4. Model download | 441 MB, about 3 minutes |
| 5. Start | all five containers up in 13 s |
| 6. Demo data | all 6 files processed in 8 minutes: 40 document chunks, 33 captioned frames, 4 transcript chunks, 595 readings |
| 7. First question | 41.9 °C at 10:50 UTC, cited, in 2.4 s; a spoken question was also answered aloud in Edge |

Two notes on that run. Other ports were used, because the defaults were busy. The daily limit of the
default Gemini models was used up, so `gemini-3.1-flash-lite` and `gemini-embedding-001` stood in; the
default models were checked with the same files on 24/12/2026. **macOS and Linux have not been tested.**

## 3. Try it

In the **AI Copilot** tab, for example:

| Ask | What happens |
|---|---|
| "What is the model number and location of this rack?" | answered from the asset record |
| "How do I replace a failed fan tray?" | answered from the manual, with page and section |
| "What was the highest exhaust temperature and when did it happen?" | answered from telemetry statistics |
| "What was the exhaust temperature at 10:20?" | that one reading, with its CSV row |
| "What was the average fan speed between 10:15 and 10:30?" | statistics for that window only (24-hour or am/pm, UTC) |
| "Have we seen a similar fan problem in past inspections?" | past reports, with citations |
| "When does the amber LED appear on the fan tray in the video?" | frames are retrieved, interpreted from the image, then cited with timestamps |
| "What is the procedure for replacing the water cooling pump?" | refused: there is no such evidence |

Then: log a finding ("Record a finding: fan 3 is below minimum speed"), confirm it in the
**Findings** tab, use the Overview button to move the inspection to findings review, and generate, submit and approve the
report in the **Reports** tab (downloadable as PDF). The **Metrics** tab shows live latency,
intent confidence and the saved model evaluations.

## 4. Voice

The AI Copilot tab has a **Voice** panel: allow the microphone, press *Start voice*, and speak.
You see the transcript, an "uncertain" emotion hint and the answer, and hear it spoken. Speaking while
it talks interrupts it. Typed messages share the same conversation and do not end the call.

**In Docker** it works out of the box: the `turn` service (coturn) relays the audio, because the
browser cannot reach the API container's address. It listens on `127.0.0.1:3478` only, so the
browser must be on the same machine. Wait for **Connected** before speaking, or the first words are
lost. The first spoken turn is slow (about 25 s) while the emotion model loads; later turns took
about 5 s.

Use a Chromium-based browser and allow the microphone. Speak synthetic or demo content only,
because audio is sent to Groq for transcription. Raw audio is never stored or logged.

## 5. Tests and development

This is not needed for the demo. It uses Python 3.11+ and FFmpeg on your PATH. Do steps 1, 2 and 4
above first, because some tests use the local models.

```bash
python -m venv .venv
.venv\Scripts\activate                       # Windows;  Linux/macOS: source .venv/bin/activate
pip install torch -c requirements.lock --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]" -c requirements.lock   # exact, tested versions
cd backend
python -m ml.train_intent                    # the model file is not committed; about a minute
cd ..
```

```bash
docker compose up -d db              # integration tests use a real PostgreSQL (port 5433)
pytest                               # 381 tests: unit + integration + e2e (no network, no keys)
pytest -m unit                       # fast, no database
pytest -m live                       # 10 tests against real Gemini/Groq/Langfuse (needs keys + langfuse container)
ruff check backend frontend eval
mypy backend/app backend/ml frontend
```

Rebuild the intent splits: `python -m ml.build_dataset`, run from `backend/` (after editing the text files).
Regenerate the evaluations: `python -m ml.train_intent` (from `backend/`),
`python eval/eval_retrieval.py`, `python eval/eval_visual.py`, `python eval/run_demo_questions.py`.
Regenerate the synthetic data: `python data/synthetic/make_telemetry.py`, `make_documents.py`,
`make_video.py`.

### Run the API and UI without Docker

Postgres and Langfuse stay in Docker. Voice then needs no relay.

```bash
docker compose stop api ui
docker compose up -d db langfuse
```

PowerShell:

```powershell
$env:DATABASE_URL="postgresql+psycopg://inspectra:inspectra@localhost:5433/inspectra"
$env:STORAGE_ROOT="C:/insp/storage"; $env:CHROMA_PATH="C:/insp/chroma"   # keep these paths short on Windows
$env:LANGFUSE_HOST="http://localhost:3000"
alembic upgrade head
uvicorn app.main:app --app-dir backend --port 8000
# in a second terminal (same venv):
streamlit run frontend/app.py
```

## 6. Project layout

```
backend/app/    API, services, ingestion, retrieval, telemetry, workflow, voice, observability
backend/ml/     intent dataset, training, inference, evaluation artefacts
frontend/       Streamlit UI and the browser microphone panel
eval/           retrieval, visual and demo-question evaluation scripts + saved results
data/synthetic/ generators and output for the telemetry, PDFs and demo video
scripts/        download_models.py, seed_demo.py
docs/           architecture, models/data, evaluation report, demo script, submission checklist
```

## 7. Notes and limits

* **Windows:** evidence is stored under nested UUID folders; keep `STORAGE_ROOT` short (for example
  `C:/insp/storage`) to stay under the 260-character path limit.
* **Free-tier limits:** Gemini calls are paced at 12 per minute, so video questions are slow.
* **Daily limit:** the Gemini free tier allows 500 language/vision and 1,000 embedding requests a day.
  After that, answers or search are reported as unavailable until the limit resets.
* **Licences:** PyMuPDF is AGPL-3.0 and `piper-tts` is GPL-3.0; the speech-emotion model is tagged MIT;
  the Piper voice's training dataset has its own licence. Details in [docs/MODELS_AND_DATA.md](docs/MODELS_AND_DATA.md).
* **Known gaps** are listed honestly in the evaluation report (§10).
