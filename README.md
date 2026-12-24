# Inspectra AI: Multimodal Field Inspection and Incident Intelligence

A voice-and-text inspection copilot. Upload a walkthrough video, PDFs and a telemetry CSV; ask
questions; get answers that cite the evidence; confirm findings; generate a report where every
statement shows where it came from (`observed`, `ml_signal`, `llm_interpretation`,
`human_confirmed`).

* A classical **ML model** decides the intent (not the LLM).
* **Retrieval** finds evidence: documents, transcripts, video frames and telemetry statistics.
* The **LLM** only writes language from numbered evidence, and its answers are validated.
* The **inspector** confirms every finding.

All demo data is **synthetic**. Hosted AI services (Gemini, Groq) only ever see synthetic data.

Documents: [Architecture](docs/ARCHITECTURE.md) ·
[Models, data, licences, hardware](docs/MODELS_AND_DATA.md) ·
[Evaluation and Testing Report](docs/EVALUATION_REPORT.md) ·
[Demo script](docs/DEMO_SCRIPT.md) · [Submission checklist](docs/SUBMISSION.md)

## 1. Requirements

* Docker Desktop (the database, Langfuse, and optionally the whole app)
* Python 3.11+ and FFmpeg on your PATH (only for running natively, tests, and the scripts)
* Free API keys: **Gemini** (https://aistudio.google.com) and **Groq** (https://console.groq.com)
* About 6 GB disk and 4 GB free RAM

## 2. Setup

```bash
# 0. Get the code
git clone https://github.com/NIHAR-SRIVASTAVA19/inspectra-ai.git
cd inspectra-ai

# 1. Python environment (needed for the scripts and tests)
python -m venv .venv
.venv\Scripts\activate                       # Windows;  Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# 2. Configuration: copy the template, then put your two keys in .env
cp .env.example .env                         # set GEMINI_API_KEY and GROQ_API_KEY

# Train the intent classifier (the model file is not committed; about a minute)
cd backend
python -m ml.train_intent
cd ..

# 3. Download the local models (Piper voice + speech-emotion model, about 440 MB)
python scripts/download_models.py

# 4. Start everything
docker compose up -d --build
```

The first build downloads CPU PyTorch and trains the intent model, so allow several minutes.

| Service | URL |
|---|---|
| App (Streamlit) | http://localhost:8501 |
| API docs | http://localhost:8000/docs |
| Langfuse (traces) | http://localhost:3000 (login `admin@inspectra.local` / `inspectra-admin`, local dev only) |

## 3. Seed the demo

```bash
python scripts/seed_demo.py
```

This creates asset **ASSET-012 (Server Rack R-12)**, starts an inspection, and uploads and
processes the synthetic telemetry CSV, the manual, three past reports and the 65 s demo video
through the API. Video processing makes about 33 Gemini calls and takes **a few minutes** on the
free tier. Add `--skip-video` for a quick start.

Then open http://localhost:8501, go to **Inspections**, and open the new inspection.

## 4. Try it

In the **AI Copilot** tab, for example:

| Ask | What happens |
|---|---|
| "What is the model number and location of this rack?" | answered from the asset record |
| "How do I replace a failed fan tray?" | answered from the manual, with page and section |
| "What was the highest exhaust temperature and when did it happen?" | answered from telemetry statistics |
| "Have we seen a similar fan problem in past inspections?" | past reports, with citations |
| "When does the amber LED appear on the fan tray in the video?" | frames are retrieved, interpreted from the image, then cited with timestamps |
| "What is the procedure for replacing the water cooling pump?" | refused: there is no such evidence |

Then: log a finding ("Record a finding: fan 3 is below minimum speed"), confirm it in the
**Findings** tab, use the Overview button to move the inspection to findings review, and generate, submit and approve the
report in the **Reports** tab (downloadable as PDF). The **Metrics** tab shows live latency,
intent confidence and the saved model evaluations.

## 5. Voice

The AI Copilot tab has a **Voice** panel: allow the microphone, press *Start voice*, and speak.
You see the transcript, an "uncertain" emotion hint, the answer, and hear it spoken. Speaking
while it talks interrupts it. Typed chat always keeps working.

**In Docker** it works out of the box: the `turn` service (coturn) relays the audio, because the
browser cannot reach the API container's address. It listens on `127.0.0.1:3478` only, so the
browser must be on the same machine. Wait for **Connected** before speaking, or the first words are
lost. The first spoken turn is slow (about 25 s) while the emotion model loads; later turns took
about 5 s.

**Natively** no relay is needed. To run the API and UI on your machine and keep Postgres and
Langfuse in Docker:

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

Use a Chromium-based browser and allow the microphone. Speak synthetic or demo content only,
because audio is sent to Groq for transcription. Raw audio is never stored or logged.

## 6. Tests

```bash
docker compose up -d db              # integration tests use a real PostgreSQL (port 5433)
pytest                               # 297 tests: unit + integration + e2e (no network, no keys)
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

## 7. Project layout

```
backend/app/    API, services, ingestion, retrieval, telemetry, workflow, voice, observability
backend/ml/     intent dataset, training, inference, evaluation artefacts
frontend/       Streamlit UI and the browser microphone panel
eval/           retrieval, visual and demo-question evaluation scripts + saved results
data/synthetic/ generators and output for the telemetry, PDFs and demo video
scripts/        download_models.py, seed_demo.py
docs/           architecture, models/data, evaluation report, demo script, submission checklist
```

## 8. Notes and limits

* **Windows:** evidence is stored under nested UUID folders; keep `STORAGE_ROOT` short (for example
  `C:/insp/storage`) to stay under the 260-character path limit.
* **Free-tier limits:** Gemini calls are paced at 12 per minute, so video questions are slow.
* **Licences:** PyMuPDF is AGPL-3.0 and `piper-tts` is GPL-3.0; the speech-emotion model is tagged MIT;
  the Piper voice's training dataset has its own licence. Details in [docs/MODELS_AND_DATA.md](docs/MODELS_AND_DATA.md).
* **Known gaps** are listed honestly in the evaluation report (§10).
