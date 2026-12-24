# Demo video script (target 8 minutes, limit 10)

Record the screen with your voice-over. Do a dry run first; video questions take 15–40 s on the
free tier, so ask them early and talk over the wait, or trim the pause when editing.

**Before recording:** `docker compose up -d`, run `python scripts/seed_demo.py`, ask one throwaway
voice question (the first one loads the emotion model and takes about 25 s), open Langfuse in a second tab, allow the
microphone, close anything showing personal data.

| Time | Show | Say |
|---|---|---|
| 0:00 | Title, README diagram | The problem: an inspector on site needs answers from video, manuals, past reports and sensor data, and every answer must be traceable. All data here is synthetic. |
| 0:40 | Architecture diagram | ML decides intent, retrieval finds evidence, the LLM only writes words, the inspector confirms. Three visual steps are separate: retrieve, interpret, ground. |
| 1:30 | Inspections → open the inspection → **Evidence** tab | Video, three PDFs and a CSV, all processed. PDFs have a role (manual or past report). |
| 2:00 | **AI Copilot** tab: "What is the model number and location of this rack?" then "How do I replace a failed fan tray?" | Intent badge and confidence from the ML model. Open the evidence expander: page and section citations. |
| 3:00 | Ask: "What was the highest exhaust temperature and when did it happen?" | Numbers computed deterministically, not by the LLM. Show the telemetry readings in the **Evidence** tab and the matching number. |
| 3:40 | Ask: "Have we seen a similar fan problem in past inspections?" | Past reports retrieved and cited. |
| 4:20 | Ask: "When does the amber LED appear on the fan tray in the video?" | Frames retrieved, then each interpreted from the image itself, then grounded. Show the frame thumbnails and timestamps. Be honest if the answer is weak. |
| 5:20 | Ask: "What is the procedure for replacing the water cooling pump?" | No evidence, so it says so and does not guess. |
| 5:50 | **Voice** (expand the Voice panel): Start voice, ask "What does the manual say is the minimum fan speed?" (say it clearly) | Transcript, emotion shown as *uncertain*, spoken answer. Speak over it once to show barge-in. State that emotion is only a tone hint. |
| 6:50 | **Findings** tab after saying "Record a finding: fan 3 is below minimum speed", then Confirm | AI suggestions are pending until the inspector confirms. |
| 7:20 | **Overview**: "Finish evidence gathering → findings review". **Reports**: Generate, show provenance badges, Submit, Approve, download PDF | Every statement is labelled. Validation notes show what was checked. |
| 8:00 | **Langfuse** trace, then **Metrics** tab | Step spans, token counts, no names or audio. Latency and saved model evaluation (intent F1 0.879). |
| 8:40 | Close | Key decisions, and the honest gaps: free-tier latency, LLM variance, unmeasured speech accuracy. |
