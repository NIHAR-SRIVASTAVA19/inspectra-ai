# Intent labelling policy

One primary intent per example = the inspector's primary requested action.

| Intent | Use when the inspector wants... | NOT this intent when... |
|---|---|---|
| asset_information | static facts about the asset or the current inspection session: identity, model, serial, manufacturer, location, status, inspector, inspection title/date/state, what evidence is attached | asking about past inspections (historical) or live sensor values (telemetry) |
| technical_explanation | a conceptual explanation: what something is, why it happens, what a reading or symptom generally means, how a component works | asking for numbered steps (procedure) or for this rack's data (telemetry) |
| historical_investigation | earlier incidents, previous inspections or reports, maintenance history, "have we seen this before", and what the uploaded video/recordings show or when something appears in them | asking what a manual says to do now (procedure) |
| telemetry_investigation | this session's sensor data: current/min/max/mean values, trends, thresholds, comparisons, anomalies, gaps in the readings | asking why a temperature matters in general (technical_explanation) |
| procedure_lookup | steps, checklists, safety precautions, how to carry out a task per the manuals | asking why (technical_explanation) |
| finding_recording | the inspector is stating an observation or asking to log, note or add a finding | asking about an existing finding's history (historical) |
| report_generation | create, preview, export, regenerate, approve or summarise the inspection report | recording a single finding |
| general_conversation | greetings, thanks, capability questions, small talk, acknowledgements, or telling the assistant not to do something | asking for information or work unrelated to the inspection (out_of_scope) |
| out_of_scope | anything unrelated to the inspection (recipes, travel, homework, home repairs) and meaningless input | greetings or remarks to the assistant (general_conversation) |

Rules: domain words (temperature, fan, report) may appear in several intents; the verb/goal decides.
Ambiguous lines are rewritten or dropped. Asset ids use the format ASSET-001 ... ASSET-099.
Video/recording questions ("when does the amber LED appear in the video?") are historical_investigation,
because recordings are part of the evidence history; the workflow adds visual retrieval for them.
