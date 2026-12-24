# Architecture

Inspectra AI is a field-inspection copilot. An inspector uploads evidence (video, PDFs, telemetry
CSV), asks questions by voice or text, and gets answers that cite that evidence. The inspector
confirms findings, and the system builds a report in which every statement shows where it came from.

All demo data is **synthetic**. Hosted AI services (Gemini, Groq) only ever receive synthetic data.

## 1. Who does what

| Concern | Done by | Never done by |
|---|---|---|
| What the user wants (intent) | **Classical ML**: TF-IDF + calibrated linear SVM | the LLM |
| Tone of voice | **Pretrained speech-emotion model**, a *hint* only | anything that changes facts, severity, routing or findings |
| Finding the evidence | **Retrieval**: Chroma vectors, SQL, deterministic telemetry statistics | the LLM |
| Writing the answer in words | **LLM** (Gemini), from numbered evidence only | deciding what is true |
| Deciding what is a finding | **The inspector** (confirm / edit / reject) | the AI |

The LLM never classifies intent, never decides retrieval, and never computes numbers. Every number
in an answer must appear in the evidence it cites, or the statement is dropped.

## 2. System diagram

```mermaid
flowchart LR
    subgraph Browser
      UI[Streamlit UI<br/>tabs: Overview, Evidence, AI Copilot,<br/>Findings, Reports, Metrics]
      MIC[Mic panel<br/>WebRTC]
    end

    subgraph API[FastAPI]
      REST[REST /api/v1]
      VOICE[Voice session<br/>aiortc]
      WF[LangGraph workflow]
    end

    UI -->|HTTP| REST
    MIC -->|WebRTC audio + data channel| VOICE
    VOICE --> STT[Groq Whisper STT]
    VOICE --> SER[Wav2Vec2 emotion<br/>tone hint only]
    VOICE --> TTS[Piper TTS]
    VOICE --> WF
    REST --> WF
    REST --> ING[Ingestion pipeline]

    ING -->|PDF text| PG[(PostgreSQL)]
    ING -->|frames, audio| FS[(Local file store)]
    ING -->|embeddings| CH[(ChromaDB)]
    ING --> GEM[Gemini<br/>embeddings + frame captions]

    WF --> ML[Intent classifier<br/>scikit-learn]
    WF --> RET[Retrieval<br/>documents / transcripts / frames]
    WF --> TEL[Telemetry analysis<br/>deterministic]
    WF --> LLM[Gemini LLM<br/>language only]
    WF --> CHK[Evidence checker]
    RET --> CH
    RET --> PG
    TEL --> PG
    WF -.->|spans, tokens,<br/>redacted| LF[Langfuse v2]
```

## 3. The chat workflow (one LangGraph graph)

```mermaid
flowchart TD
    A[input] --> B[intent<br/>ML classifier]
    B --> C[context<br/>asset + inspection]
    C --> R{route}
    R -->|asset info| N1[asset record]
    R -->|procedure / explanation| N2[manual chunks]
    R -->|history| N3[past reports + transcripts]
    R -->|telemetry| N4[telemetry analysis]
    R -->|low confidence| N5[clarifying question]
    R -->|general| N6[small talk]
    R -->|finding| N7[capture finding]
    R -->|report| N8[generate report]
    N1 & N2 & N3 & N4 --> F[frames<br/>only for visual questions:<br/>retrieve + interpret]
    F --> G[generate<br/>LLM from numbered evidence<br/>+ validation + frame check]
    G --> P[persist]
    N5 & N6 & N7 & N8 --> P
```

* **One workflow, not many agents.** Explicit nodes can each be timed, tested and traced.
* **Fallback.** Intent confidence below the threshold (0.58) routes to a clarifying question
  instead of guessing.
* **Conversation context** (`workflow/conversation.py`). The last six messages are loaded into the
  typed state. A follow-up ("when did that start?") is completed with the question it refers to, and
  the same ML classifier reads it. Earlier turns are never evidence and cannot be cited.
* **Time windows.** Clock times in a question produce a stored analysis for that window, so the
  numbers still trace to a row. These rows are not listed in reports.
* **Voice and text share the same graph.** A voice turn only adds speech-to-text before it and
  text-to-speech after it.

### Answer validation (`services/answer_service.py`)

1. **No evidence found:** refuse; the LLM is not even called.
2. The LLM must return JSON: statements, each citing evidence keys (`E1`, `E2`…).
3. A statement with no citation, or citing evidence that does not exist, is dropped.
4. A statement containing a number that is not in its cited evidence is dropped.
5. Invalid JSON: retried up to 3 times, then a safe message that still lists the retrieved evidence.
6. LLM unavailable: the evidence is shown with an "unavailable" notice.
7. **Provenance is assigned by code**, never by the LLM (see §5).

### Visual evidence: three separate modules

| Module | Question it answers | Output |
|---|---|---|
| `retrieval/frame_retriever.py` | Which frames might be relevant? | candidate frames (a caption is only a search aid) |
| `services/visual_interpretation.py` | What does this frame actually show? | an interpretation made from the **image itself** |
| `workflow/grounding.py` | May an answer claim this? | grounded only if the cited frame was interpreted and judged positive |

If the user asks what the video shows and no cited frame is grounded, the chat answer starts by
saying it cannot be confirmed from the video.

## 4. Data model (PostgreSQL, 16 tables, Alembic migrations 0001–0009)

`assets` · `inspections` · `evidence_files` · `telemetry_readings` · `telemetry_analysis_results` ·
`document_chunks` · `video_frames` · `transcript_chunks` · `conversations` · `messages` ·
`message_evidence` · `workflow_executions` · `findings` · `finding_evidence` · `reports` ·
`report_evidence`

Vectors live in ChromaDB (one collection, metadata filters for asset, inspection, role, source type).
Chunk IDs are the same in Postgres and Chroma. Files live on the local filesystem under
`assets/{asset}/inspections/{inspection}/evidence/{evidence}/original/`.

Design points that matter:

* Inspection status moves only `draft → in_progress → findings_review → completed`.
* `evidence_files` is unique per inspection on the file hash (re-uploading is a no-op).
* PDFs must declare a role (`manual` or `historical_report`) so procedure questions search manuals
  and "have we seen this before" questions search past reports.
* Reprocessing is idempotent: deterministic IDs, delete-then-insert.

## 5. Provenance and review

Every statement carries exactly one label:

| Label | Meaning |
|---|---|
| `observed` | taken directly from data (a telemetry statistic, a document quote) |
| `ml_signal` | produced by a model (intent, emotion) |
| `llm_interpretation` | written by the LLM from evidence |
| `human_confirmed` | the inspector confirmed or wrote it |

AI-suggested findings start `pending_review`. Only the inspector moves them to `confirmed`,
`edited` or `rejected`, and each of those is final. The AI's original wording is kept even after an
edit. Only confirmed findings appear in a report's findings section, and the report validator
checks provenance labels, uncited statements and that telemetry numbers match stored results.

## 6. Voice (FR-4)

```
browser mic ──WebRTC/RTP──► turn detection (energy VAD) ──► quality check (empty / noisy)
                                       │
                         ┌─────────────┴─────────────┐
                         ▼                           ▼
                  Groq Whisper STT           Wav2Vec2 emotion (parallel)
                         └─────────────┬─────────────┘
                                       ▼
                              same chat workflow
                                       ▼
                 Piper TTS ──► 20 ms frames ──RTP──► browser speaker
```

* Events (transcript, emotion, answer, errors, state) travel over a WebRTC data channel.
* Raw audio is processed in memory and is never stored or logged.
* No STUN is used. Natively the browser and API connect directly. In Docker the browser relays
  audio through a local TURN server (coturn, bound to 127.0.0.1); nothing leaves the machine.
* Barge-in: speaking while the assistant talks stops playback and handles the new turn.
* Failures: mic denied, connection failed, empty audio, noisy audio, STT failure, SER failure,
  TTS failure are all handled with a visible message, and typed chat always remains available.

## 7. Observability (TS-6)

Langfuse v2 (needs only Postgres) receives one trace per chat turn: a span per workflow step, a
generation per LLM, embedding and vision call (model and sizes; token usage for the LLM), and spans for voice steps. Everything
passes through one redaction filter (emails, phone numbers, configured names). Answers, evidence
text and audio are never sent. A broken Langfuse never affects an answer. The same timings are also
stored in `workflow_executions` and shown in the Metrics tab.

## 8. Module map

```
backend/app/
  api/            HTTP routes (thin)
  schemas/        Pydantic request/response + evidence/provenance types
  db/             SQLAlchemy models, session, Alembic migrations
  repositories/   database access
  services/       business logic (chat, answers, findings, reports, STT/TTS/SER, LLM, ...)
  ingestion/      per-file-type processors: PDF, CSV, video (registered in one place)
  retrieval/      text + transcript retrieval, frame retrieval, Chroma wrapper
  telemetry/      CSV parsing, thresholds.yaml, deterministic analysis
  workflow/       LangGraph state, routing, nodes, grounding
  voice/          audio helpers, turn manager, session, WebRTC transport
  observability/  Langfuse tracer, redaction, traced LLM
  storage/        local file store
backend/ml/       intent dataset, training script, inference, evaluation artefacts
frontend/         Streamlit pages and tabs, API client, voice panel (HTML/JS)
eval/             retrieval and visual evaluation scripts + saved results
data/synthetic/   generators and output for telemetry, PDFs and the demo video
```

## 9. Key decisions

| Decision | Why |
|---|---|
| Classical ML for intent | the assignment requires it, and it is fast, cheap and measurable |
| LangGraph single workflow | explicit, testable steps instead of opaque agents |
| Groq Whisper for STT | free tier, timestamped segments, fast |
| Piper for TTS | free, local, no network |
| Local filesystem, no MinIO | one fewer service to run; the store sits behind a small interface |
| Langfuse v2 | v3 needs ClickHouse, Redis and S3; v2 needs only Postgres ("lightest setup") |
| Chroma embedded | no extra server |
| Postgres from the start | no SQLite/Postgres drift; tests use real Postgres |
| Synthetic demo video | no real footage is allowed; known frame timestamps make visual claims testable |
| SER is a hint only | emotion accuracy cannot be measured here, so it must not affect facts |

## PDF reading (tables, figures, scanned pages)

Each PDF page is read by what it contains (`backend/app/ingestion/document.py`):

| Page content | How it is read | Stored as |
|---|---|---|
| Text | PyMuPDF text layer, headings from font/numbering | `text` chunks |
| Ruled table | `find_tables()` → `Columns: … / Row n: Col=value`; caption kept; split by rows with the column header repeated | `table` chunks |
| Chart / image / drawing | Rendered and described by the vision model; the caption and any printed labels come from the text layer, so exact numbers stay exact | `figure` chunks, labelled "AI-described" |
| Scanned page (almost no text, mostly image) | Local OCR (RapidOCR, PP-OCRv6 small, ~31 MB, CPU) with per-line confidence; low-confidence lines are dropped and reported | `ocr` chunks with a confidence score |

Warnings (skipped figure, OCR line dropped, limit hit) are stored in `evidence_files.processing_notes` and
shown in the Evidence tab. Limits: `PDF_MAX_PAGES`, `PDF_MAX_OCR_PAGES`, `PDF_MAX_FIGURES`; switches:
`PDF_OCR_ENABLED`, `PDF_DESCRIBE_FIGURES`. Known limits: borderless tables are read as plain text, a
table inside a scanned page is plain OCR text, figure descriptions are LLM-written, OCR can misread.

## Retry and circuit breaker (`services/retry.py`)

Every external model call (Gemini text, vision, embeddings; Groq speech-to-text) goes through
`call_with_retry`: transient errors (429, 5xx, 408, network) are retried with exponential backoff and
jitter, `Retry-After` / "retry in Ns" hints are honoured, a daily-quota 429 or any other 4xx fails at once,
and a total deadline bounds the wait. After 4 consecutive transient failures a per-service circuit opens for
30 s so a dead service fails fast; one trial call then closes it. Embeddings previously had no retry.
