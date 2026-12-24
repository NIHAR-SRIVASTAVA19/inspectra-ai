# Submission checklist

## Deliverables

| # | Deliverable | Where | Status |
|---|---|---|---|
| 1 | Repository: source, dependencies, config, tests, `.env.example` | repo root | pushed to a private GitHub repository; **give the reviewers access or make it public** |
| 2 | Architecture document | `docs/ARCHITECTURE.md` | done |
| 3 | README: clone, models, `docker compose up`, seed, open UI | `README.md` | done; setup and model downloads rechecked from a fresh GitHub clone on 24/12/2026 |
| 4 | Model and dataset document (licences, hardware, context, latency) | `docs/MODELS_AND_DATA.md` | done |
| 5 | Evaluation and Testing Report | `docs/EVALUATION_REPORT.md` | done |
| 6 | Demo video, 5–10 minutes | follow `docs/DEMO_SCRIPT.md` | **you record it** |
| 7 | Submission email | below | **you send it** |

## Before you submit

1. Grant the reviewers access to the repository (or make it public). `.env`, `models/` and keys
   are not committed.
2. Rotate or revoke your Gemini and Groq keys if the repo or this folder was ever shared with them in it.
3. Record the demo video and upload it (link must be viewable by the reviewers).
4. Re-run `pytest` and `ruff check backend frontend eval` one last time.
5. Put your name in the email subject.

## Email draft

**Subject:** AI Task Submission: Multimodal Field Inspection & Incident Intelligence - [Your Name]

Hello,

Please find my submission for the Multimodal Field Inspection & Incident Intelligence task.

* Repository: [link]
* Demo video (about 8 minutes): [link]
* Documents (in `docs/`): Architecture, Models and Data, Evaluation and Testing Report

**Summary.** Inspectra AI is a voice and text copilot for field inspections. A classical ML model
(TF-IDF plus calibrated linear SVM, test accuracy 0.881, macro-F1 0.879) classifies intent, with a
0.58 confidence fallback to a clarifying question. Retrieval over documents, transcripts, video
frames and deterministic telemetry statistics supplies the evidence; the LLM only writes language
from numbered evidence, and answers are validated for citations and numbers. Visual retrieval,
interpretation and grounding are separate modules. Findings stay pending until the inspector
confirms them, and reports label every statement with its provenance. Voice runs over WebRTC with
Groq speech-to-text, a speech-emotion model used only as a tone hint, and local Piper
text-to-speech. Langfuse v2 traces every turn with personal data redacted.

**Key decisions.** Single LangGraph workflow instead of multiple agents; Groq Whisper and Piper
instead of Sarvam; local filesystem instead of MinIO; Langfuse v2 for the lightest setup;
PostgreSQL from the start; a synthetic demo video with known frame timestamps so visual claims
are testable.

**Incomplete or weak, stated plainly.**
* Voice was tested in a browser with a recorded voice (about 5 s per warm turn, 3 turns only);
  speech-to-text accuracy and emotion accuracy were not measured.
* Answers vary between runs with the free-tier LLM.
* Some everyday phrasings fall below the confidence threshold and get a clarifying question.
* The vision model can miss a small object in a frame; the answer then says no frame shows it.
* Seasons and dates such as "last winter" are not read; only clock times are.
* Not built: splitting complex questions into sub-questions.
* Follow-up detection and time-window reading are rule-based; dates and seasons are not read.
* The first voice turn in Docker takes about 25 s while the emotion model loads.
* All data is synthetic, so the reported scores say nothing about real inspections.

Details and numbers are in `docs/EVALUATION_REPORT.md` (§10 lists every known gap).

Thank you for your time.

[Your Name]
