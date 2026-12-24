# Evaluation and Testing Report

All numbers below come from saved result files or from runs I made on the development laptop
(Intel i5-12450H, 15.7 GB RAM, no GPU). Where something is **not measured**, it says so.
All data is synthetic, so these figures show that the system behaves correctly on this corpus.
They are **not** a claim about performance on real inspections.

| Result file | Produced by |
|---|---|
| `backend/ml/artifacts/eval_report.json`, `confusion_matrix.png` | `python -m ml.train_intent` (from `backend/`) |
| `eval/results/retrieval_gemini.json` | `python eval/eval_retrieval.py` |
| `eval/results/visual_gemini.json` | `python eval/eval_visual.py` |
| `eval/results/demo_chat_run.json` | `python eval/run_demo_questions.py` |

## 1. Intent classification (ML component)

**Data:** 4,500 AI-written examples, 9 classes (one is `out_of_scope`), stratified
3,150 / 675 / 675 split (see `docs/MODELS_AND_DATA.md`).

**Model selection (5-fold cross-validation on the training split, same TF-IDF features):**

| Model | Macro-F1 | Log-loss |
|---|---|---|
| Logistic regression | 0.898 ± 0.006 | 0.380 |
| **Linear SVM + probability calibration (selected)** | 0.902 ± 0.007 | 0.335 |
| Multinomial Naive Bayes | 0.860 ± 0.009 | 0.489 |

Models within one standard deviation of the best F1 count as tied; the lower log-loss wins.

**Test set (675 examples): accuracy 0.881, macro-F1 0.879.** Nothing was
chosen from its score. It is not fully untouched: after the first run on this data, a few training
examples were added to fix failing integration tests and demo questions.

| Intent | Precision | Recall | F1 |
|---|---|---|---|
| asset_information | 0.93 | 0.93 | 0.933 |
| finding_recording | 0.94 | 0.97 | 0.954 |
| general_conversation | 0.85 | 0.76 | 0.803 |
| historical_investigation | 0.87 | 0.89 | 0.882 |
| out_of_scope | 0.75 | 0.64 | 0.691 |
| procedure_lookup | 0.95 | 0.93 | 0.940 |
| report_generation | 0.90 | 0.96 | 0.929 |
| technical_explanation | 0.80 | 0.93 | 0.864 |
| telemetry_investigation | 0.93 | 0.91 | 0.919 |

![Confusion matrix on the test set](../backend/ml/artifacts/confusion_matrix.png)

The weakest class is `out_of_scope`: "off topic" has no vocabulary of its own.

**Fallback threshold = 0.58** (chosen on validation only). Rule: the highest threshold that
still acts on at least 90% of in-domain messages while at least 95% of acted-on predictions are
correct. Training stops with an error if no threshold meets both.
* Validation: 90.2% acted on, 95.5% of those correct.
* Test: 11.2% of in-domain messages get a clarifying question.

**Harder checks (never trained on):**
* 45 informally phrased messages: 75.6% labelled correctly, 28.9% asked to clarify,
  4 wrong and acted on. This is a better guide to real use than the test score.
* 130 off-topic lines: 92.3% handled safely (clarified or treated as small talk).
  The rest reach a task route.

**Rules outside the model:** negated requests ("don't generate the report") never create a report
or finding; input with no words is never acted on; a follow-up question with nothing to refer to
is clarified.

**Demo questions:** "What is the minimum permitted fan speed for this rack?" and "What was the
rack's power consumption last winter?" score just below the threshold and draw a clarifying
question. The demo run file and latency figures (`intent` step about 7 ms average, 13 ms p95) were
recorded with the earlier 8-class model and have not been re-measured.

## 2. Retrieval (documents and past reports)

17 answerable and 4 unanswerable questions over 40 chunks, using real Gemini embeddings
(`gemini-embedding-2`). A hit means the expected file and section appear in the top k.

| Setting | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|
| No filter | 0.882 | 1.000 | 1.000 | 0.941 |
| Filtered by document role | 0.941 | 1.000 | 1.000 | 0.971 |

The role filter (manual vs. historical report) fixes the two top-1 misses.

**Score separation (important):** top-1 similarity for answerable questions was at least 0.761
(mean 0.801), and for unanswerable ones at most 0.702 (mean 0.644) on this eval. In the live chat, the unanswerable
"water cooling pump" question once scored 0.731 against the manual. Similarity alone therefore
**cannot** refuse reliably, so the relevance floor is only 0.68 (it drops clearly irrelevant
chunks), and the real refusal comes from the LLM's "insufficient evidence" answer plus the
citation checks (§5).

## 3. Visual retrieval, interpretation and grounding

33 frames indexed from the 65 s synthetic video, with known ground truth for when the LED is
amber (18 s to 50 s). 6 questions about things in the video, 3 about things that are not.

| Measure | Result |
|---|---|
| Frame retrieval hit@1 / hit@3 / hit@5 | 0.83 / 1.00 / 1.00 |
| Grounded citations whose timestamp falls inside the true interval | 6 / 6 |
| Frame-level interpretation accuracy (27 interpreted frames) | 96.3% |
| False groundings on things absent from the video (smoke, dirty filter, red LED) | 0 / 3 |

How the first run went wrong: Gemini counted a frame as "answering" a yes/no question even when
the answer was no (accuracy 77%, 1 false grounding). Renaming the field to
`shows_what_was_asked` and tightening the prompt fixed it. A separate test checks frame
timestamps without any model by counting amber pixels in each extracted frame (amber at 18 s,
none at 16 s).

Limits: 9 questions on one synthetic video. An earlier demo run answered "When does the amber LED
appear?" from the narration, not from a frame. This is now handled in code: confirmed frames lead
the answer and narration is labelled "not visual proof". Rechecked with the real models on
24/12/2026: the answer led with frames at 18.0 s, 26.0 s and 32.0 s (true interval 18 to 50 s).
Frame interpretation itself can still miss a small object: the cable over the rear grille was not
confirmed from any frame.

## 4. Speech and voice

| Component | Result |
|---|---|
| Groq Whisper (`whisper-large-v3-turbo`) | 0.36 s for a 3 s question. Heard "rack" as "wreck" on Piper audio. **No word-error-rate was measured.** |
| Turn detection / empty / noisy audio | tested on synthetic audio (unit tests); thresholds are **untuned on real recordings** |
| Speech emotion (Wav2Vec2) | loads in 0.46 s; 0.17 s for 3 s of audio; about 840 MB RAM. **Accuracy unmeasured** (no labelled emotional speech here). On the neutral demo narration it returned calm, sad and angry on different segments, so its output is only a hint |
| Piper TTS | first call 1.45 s (model load), then 0.27 s for a 107-character answer (8.6 s of audio) |
| Real WebRTC round trip | passes against the real server with a Piper-spoken question: transcript, answer and spoken reply all return (fake STT/LLM/TTS in that test) |
| **Voice end-to-end latency in a browser** (Docker with TURN relay, Edge fed a Piper-spoken question, real Groq and Gemini, asset question) | first turn 24.1 s (emotion model load 18.6 s); two warm turns 4.5 s and 5.0 s: STT ≈ 0.4 s, answer 3.4–4.0 s, Piper ≈ 0.4 s, emotion ≈ 0.6 s in parallel. Only 3 turns; not tried with a physical microphone |

How emotion is used: it is shown as "uncertain", always stored, and passed to the LLM prompt as a
tone hint only if its confidence is at least 0.5. It never changes intent, retrieval, severity
or findings. A test confirms that a low-confidence emotion never reaches the prompt.

## 5. Grounding, refusal and honesty checks

Each is covered by an automated test.

* **Numbers must come from evidence:** a statement containing a number absent from its cited
  evidence is dropped. Telemetry numbers in answers and reports are checked against stored results.
* **Uncited statements are dropped** (answers) or flagged (reports).
* **No evidence, no LLM call:** the system refuses directly.
* **AI never appears human-confirmed:** provenance is assigned by code; an LLM claiming
  `human_confirmed` is overwritten. AI findings stay `pending_review` until the inspector acts.
* **No visual claim without an interpreted, cited frame.**
* **Invalid LLM output / LLM outage** gives a safe fallback that still lists the evidence.

**Refusal behaviour on the demo corpus** (container run; the question list is in
`eval/run_demo_questions.py`):

| Question | Expected | Got |
|---|---|---|
| Procedure for replacing the water cooling pump (not in any document) | refuse | **refused**: "I couldn't find evidence in this inspection's files to answer that, so I won't guess." |
| Is there any smoke visible in the video? (none) | refuse | **refused**, and no frame was grounded |
| What about that one? (ambiguous) | clarify | **clarifying question** |
| Power consumption last winter (only 2 hours of November data exist) | refuse | **answered with the November window**: the answer states "Between 2026-11-18 09:00 and 10:59 UTC…", so the period is visible, but it does not say winter is not covered. **A real miss** |

**The demo-question run is noisy.** Of 11 questions, 9 behaved as expected on the native run and 8
on the container run. Differences between runs came from the LLM, not the code:
* "Have we seen a similar fan problem…" was answered correctly in one run and refused in
  another (4 chunks retrieved, none cited), with `gemini-3.5-flash-lite`. An end-to-end review
  later saw it answer that no similar fault existed. After the fix (statements about what the
  evidence lacks are rejected, and the prompt says an earlier fan fault counts), it found the
  fan 3 bearing fault in 3 of 3 tries on 24/12/2026.
* Before I tightened the prompt, the pump question was "answered" with a sentence saying nothing
  was found (cited, so it passed the checks but was a refusal in substance). Adding an explicit
  rule fixed that case; my first version of that rule made the history question over-refuse, so I
  narrowed it. This is prompt tuning against a small set, so treat these as indicative only.

## 6. System latency (Metrics tab, container run, 11 turns)

These figures and the refusal table above come from the run made before the 24/12/2026 fixes.

| Measure | Value |
|---|---|
| Chat turn, end to end: average / p50 / p95 | 8.5 s / 3.6 s / 37.9 s |
| `intent` | 7 ms avg |
| `documents` retrieval | 555 ms avg |
| `telemetry` analysis | 537 ms avg |
| `generate` (LLM answer) | 3.5 s avg, 7.2 s p95 |
| `history` (retrieval + frame interpretation) | **19.6 s avg, 32.1 s p95** |

The slow part is video: answering a visual or history question interprets several frames, one
Gemini call each, and the free tier is paced at 12 requests per minute. All 11 turns were traced
in Langfuse. Tokens per call are on the generation records in Langfuse.

## 7. Telemetry analysis

The statistics (min, max, mean, exceedance counts) are plain Python. A test compares them against
an independent pandas calculation on the synthetic CSV. The CSV contains injected defects (missing
values, a corrupt timestamp, a duplicate timestamp) and the parser keeps invalid readings as
invalid, never as zero, and writes an error log. In the demo, fan speed fell to 2234 rpm with 15
readings outside the 3000 rpm minimum, and the maximum exhaust temperature was 41.9 °C.

## 8. Test suite

**297 default tests pass; 10 live tests are opt-in.** `ruff` and `mypy --strict` are clean.

| Group | Count | What it covers | Run it |
|---|---|---|---|
| unit | 203 | status rules, parser, analysis, chunking, answer validation, grounding, intent model, audio/turn logic, redaction | `pytest -m unit` |
| integration | 91 | API + real PostgreSQL: assets, evidence, telemetry, documents, chat workflow, findings, reports, voice session logic, tracing | `docker compose up -d db` then `pytest -m integration` |
| e2e | 3 | a full inspection through the real Streamlit app (PDFs, telemetry and video; procedure, telemetry, historical and visual questions; finding to approved report); a real WebRTC round trip and a refused voice offer | `pytest -m e2e` |
| live | 10 | real Gemini, Groq and Langfuse | add keys, `docker compose up -d langfuse`, then `pytest -m live` |

All tests are deterministic except the live ones: the LLM, embeddings, speech-to-text and vision
are replaced by fakes in the default run. Default tests never send traces to Langfuse.

## 9. Bugs found by running the real thing (and fixed)

* Two PDFs processed at the same moment crashed Chroma ("Could not connect to tenant"): found
  only by seeding the demo, fixed with a lock plus a regression test.
* Frame interpretation counted "no" answers as positive (see §3).
* The transcript chunker merged lines across a 9 s silence, citing the wrong time.
* A voice noise rule treated speech in a loud room as silence.
* aiortc's default STUN server added 5 s to connecting and contacted an external server.

## 10. Known gaps and limits

**Found by an end-to-end review on 24/12/2026 and fixed, with regression tests** (`test_audit_regressions.py`):
a history question answered "nothing describes a similar fault" while citing the report that did; a
visual question answered from narration although frames showed it; a transcript line invented past
the end of the video; questions saved as findings; no time given for maximum and minimum readings; a
fresh clone failing without a trained model. The history, visual, telemetry-time and
question-handling fixes were rechecked with the real models.

**Still weak:**
* Some everyday phrasings ("What is the minimum permitted fan speed?", "Summarize this inspection")
  fall below the 0.58 threshold and get a clarifying question.
* The vision model can miss a small object (the cable over the rear grille); the answer then says no
  frame shows it.
* Only the top three frames are read, so a timestamp means "visible at", not "first appears at".
* "Is fan 3 broken?" is refused: the fan speed telemetry is not recorded per fan.
* Live voice gives no message for silence or constant background noise.

* **Not measured:** speech-to-text accuracy and emotion accuracy. The browser voice panel was
  exercised in Edge with a recorded voice, not with a person at a microphone.
* **Not built:** splitting complex questions into sub-questions, image evidence processing beyond
  storage.
* **Follow-ups are rule-based:** a question is treated as a follow-up only if it uses words such as
  "it", "that" or "what about". Other elliptical questions are read on their own. Tested with fakes,
  not yet with the live model.
* **Time windows:** only clock times ("between 10:15 and 10:30", "after 10:30") are read, on the
  first day of the data. Words such as "last winter" or dates are not.
* **LLM variance:** answers vary between runs (see §5). The citation and number checks prove an
  answer's numbers and sources exist, **not** that every sentence is a faithful paraphrase.
* Inspector-written text is not number-checked.
* If embedding fails midway through a video, Chroma can be left half-updated; retry fixes it.
* A report generated from chat can leave an orphan PDF if the turn later fails.
* Voice through Docker relies on a TURN relay bound to this machine, with a fixed development
  password. Using it from another computer would need a public relay address and real
  credentials.
* Redaction knows only the configured names; other names someone says are not removed.
* Only synthetic data was used; the thresholds (intent τ, noise cut-offs, SER cut-off) are set on
  synthetic data and would need re-tuning on real recordings.
