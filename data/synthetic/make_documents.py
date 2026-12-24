"""Generate synthetic PDFs for the demo: a technical manual and historical inspection reports.

All content is invented for this assessment (no real operational data). Facts are kept
consistent with backend/app/telemetry/thresholds.yaml and the demo telemetry/video.

Run:  python data/synthetic/make_documents.py
"""
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

OUT = Path(__file__).parent / "docs"
PAGE_W, PAGE_H = 595, 842
MARGIN_X, TOP, BOTTOM = 56, 80, 780
BODY, H1, H2 = 10, 14, 11.5
FONT, BOLD = fitz.Font("helv"), fitz.Font("hebo")

# ---- content: ("h", text) heading, ("p", text) paragraph, ("b", text) bullet/step line ----
MANUAL_TITLE = "Rack R-12 Cooling, Power and Environmental Manual (MAN-R12-001)"
MANUAL = [
    ("h1", "1 Introduction and Scope"),
    ("p", "This manual describes the cooling, power and environmental limits for Server Rack R-12 "
          "(asset code ASSET-012), a 42U rack installed in Data Hall B, Row 4. It is intended for "
          "inspectors and technicians performing routine and incident inspections. This is a "
          "synthetic document created for an assessment exercise."),
    ("p", "The rack contains two power distribution units (PDU-A and PDU-B), a four-fan cooling "
          "tray mounted at the top of the cabinet, a rack-mounted UPS and temperature, humidity "
          "and fan-speed sensors reporting to the monitoring system once per minute."),
    ("h1", "2 Safety"),
    ("h2", "2.1 General precautions"),
    ("p", "Only trained staff may open the rack. Wear safety glasses and an ESD wrist strap when "
          "working near live equipment. Never insert tools into a fan that is still rotating. "
          "Report any burning smell, smoke or visible damage immediately and stop work."),
    ("h2", "2.2 Lockout and tagout"),
    ("p", "Before replacing a fan tray, PDU outlet or power supply, isolate the affected feed and "
          "apply a lockout tag. Confirm absence of voltage with a rated meter. Remove the tag only "
          "after the work is signed off by the inspector."),
    ("h2", "2.3 Personal protective equipment"),
    ("p", "Required PPE for rack work: safety glasses, ESD wrist strap, insulated gloves when "
          "working on PDUs, and hearing protection when fan noise exceeds the hall limit."),
    ("h1", "3 System Description"),
    ("h2", "3.1 Rack layout"),
    ("p", "PDU-A is mounted on the left rear rail and PDU-B on the right rear rail. Each server "
          "is dual-corded to both PDUs. The cooling tray holds four hot-swappable fans numbered "
          "1 to 4 from left to right. The dust filter is fitted behind the front door."),
    ("h2", "3.2 Status LEDs"),
    ("p", "Each PDU and the fan tray carry a status LED. Green means normal operation. A steady "
          "amber LED is a warning: a fan has fallen below its minimum speed, or power supply "
          "redundancy has been lost. A blinking amber LED means the sensor link to the monitoring "
          "system has been lost. A red LED indicates a fault that requires immediate action. "
          "An LED that is off means no power is reaching the unit."),
    ("h1", "4 Environmental Limits"),
    ("h2", "4.1 Inlet temperature limit"),
    ("p", "The maximum permitted server inlet temperature is 27 degrees C. Readings above 27 "
          "degrees C are an exceedance and must be recorded as a finding."),
    ("h2", "4.2 Exhaust temperature limit"),
    ("p", "The maximum permitted exhaust temperature is 38 degrees C. A sustained exhaust "
          "temperature above 38 degrees C normally indicates reduced airflow through the rack, "
          "for example from a failed fan, a blocked filter or missing blanking panels."),
    ("h2", "4.3 Humidity range"),
    ("p", "Relative humidity must stay between 20 percent and 80 percent. Humidity above 80 "
          "percent risks condensation; humidity below 20 percent increases the risk of "
          "electrostatic discharge damage."),
    ("h1", "5 Cooling System"),
    ("h2", "5.1 Fan speed"),
    ("p", "Nominal fan speed is about 6200 rpm. The minimum permitted fan speed is 3000 rpm. "
          "A fan running below 3000 rpm is considered degraded and triggers an amber warning LED."),
    ("h2", "5.2 Fan failure and degradation"),
    ("p", "When a fan slows or stops, the remaining fans ramp up to compensate, which increases "
          "noise. A rising grinding or whining noise is an early sign of bearing wear. Because "
          "airflow drops while the servers keep producing heat, exhaust temperature rises, "
          "typically a few minutes after the fan speed falls."),
    ("h2", "5.3 Airflow and blanking panels"),
    ("p", "Blanking panels must cover every unused rack unit. Missing panels allow warm exhaust "
          "air to recirculate to the server inlets, raising inlet temperature. Cable bundles must "
          "not obstruct the exhaust grille at the rear of the rack."),
    ("h2", "5.4 Dust filters"),
    ("p", "The front dust filter must be inspected every three months and cleaned or replaced "
          "when visibly clogged. A clogged filter restricts airflow and causes fans to run faster "
          "and hotter than normal."),
    ("h1", "6 Power"),
    ("h2", "6.1 Circuit power limit"),
    ("p", "Total power draw for the rack must not exceed 5000 W. A short spike above 5000 W "
          "should be recorded; a sustained overload may trip the PDU breaker."),
    ("h2", "6.2 PDU phases and breakers"),
    ("p", "Load should be balanced between PDU-A and PDU-B. If a PDU breaker trips, do not reset "
          "it until the cause has been identified and the load reduced."),
    ("h2", "6.3 UPS"),
    ("p", "The UPS provides about ten minutes of runtime at full load. Test the battery every "
          "six months. A swollen or leaking battery must be removed from service immediately."),
    ("h1", "7 Procedures"),
    ("h2", "7.1 Replace a cooling fan"),
    ("b", "Step 1: Put on safety glasses and an ESD wrist strap and notify the operations desk."),
    ("b", "Step 2: Identify the failed fan using the tray LEDs and confirm its speed on the "
          "monitoring screen."),
    ("b", "Step 3: Release the two thumb screws and slide the fan out of the tray. The fans are "
          "hot-swappable, so the rack may stay powered."),
    ("b", "Step 4: Insert the replacement fan until the connector seats, and tighten the thumb "
          "screws."),
    ("b", "Step 5: Verify the new fan reaches about 6200 rpm within two minutes and the LED "
          "turns green. Record the old fan's serial number."),
    ("h2", "7.2 Reset a tripped PDU breaker"),
    ("b", "Step 1: Reduce the load by powering down non-critical servers on the affected PDU."),
    ("b", "Step 2: Check outlets and cables for heat damage or discolouration."),
    ("b", "Step 3: Reset the breaker once and watch the load. If it trips again, stop and "
          "escalate to the electrical team."),
    ("h2", "7.3 Clean the dust filter"),
    ("b", "Step 1: Open the front door and slide the filter frame out."),
    ("b", "Step 2: Vacuum the filter from the clean side. Do not use compressed air inside the "
          "hall."),
    ("b", "Step 3: Replace the filter if the mesh is torn or still restricts airflow, then "
          "refit it and close the door."),
    ("h2", "7.4 Respond to an over-temperature alarm"),
    ("b", "Step 1: Check the fan tray LEDs and fan speeds first."),
    ("b", "Step 2: Check the dust filter, blanking panels and cable routing at the rear."),
    ("b", "Step 3: If exhaust temperature stays above 38 degrees C for more than ten minutes, "
          "notify the operations desk and prepare to reduce load."),
    ("h1", "8 Inspection Checklist"),
    ("p", "During every inspection verify: status LEDs are green; all four fans are above 3000 "
          "rpm; inlet temperature is at most 27 degrees C and exhaust at most 38 degrees C; "
          "humidity is between 20 and 80 percent; the dust filter is clean; blanking panels are "
          "complete; cables do not block the exhaust; PDU load is balanced; and no unusual noise, "
          "smell or vibration is present."),
    ("h1", "9 Troubleshooting"),
    ("p", "Symptom: louder fans and rising exhaust temperature. Likely cause: fan bearing wear "
          "or a clogged dust filter. Check the fan speeds and replace the degraded fan."),
    ("p", "Symptom: steady amber LED on a PDU. Likely cause: lost power redundancy or an "
          "overloaded feed. Check both feeds and the load balance."),
    ("p", "Symptom: humidity above 80 percent. Likely cause: HVAC maintenance or a failed "
          "dehumidifier. Check the hall cooling plant and monitor until humidity recovers."),
]

IR_0214 = [
    ("h1", "1 Inspection Summary"),
    ("p", "Report IR-2026-0214. Routine quarterly inspection of Server Rack R-12 (ASSET-012) "
          "carried out on 14 February 2026 by the facilities inspection team. This is a "
          "synthetic document created for an assessment exercise. Overall condition: "
          "satisfactory with minor findings."),
    ("h1", "2 Findings"),
    ("h2", "2.1 Dust filter"),
    ("p", "The front dust filter was moderately clogged. It was cleaned on site and refitted. "
          "No airflow restriction was measured afterwards."),
    ("h2", "2.2 Cable routing"),
    ("p", "A cable bundle at the rear partially covered the exhaust grille. The bundle was "
          "re-routed and tied to the left rail."),
    ("h2", "2.3 Environmental readings"),
    ("p", "Inlet temperature averaged 22 degrees C and humidity averaged 45 percent during the "
          "visit. All four fans ran at approximately 6200 rpm and all status LEDs were green."),
    ("h1", "3 Follow-up Actions"),
    ("p", "Re-inspect the dust filter at the next quarterly visit. No unresolved items."),
]

IR_0719 = [
    ("h1", "1 Inspection Summary"),
    ("p", "Report IR-2026-0719. Incident inspection of Server Rack R-12 (ASSET-012) carried out on "
          "19 July 2026 after a monitoring alarm for high exhaust temperature. This is a "
          "synthetic document created for an assessment exercise. Overall condition: "
          "degraded; corrective action taken."),
    ("h1", "2 Findings"),
    ("h2", "2.1 Fan 3 bearing wear"),
    ("p", "Fan 3 produced a grinding noise and ran at about 2400 rpm, below the 3000 rpm minimum. "
          "The remaining fans were running at maximum speed. The steady amber LED on the fan tray "
          "was on when the inspector arrived."),
    ("h2", "2.2 High exhaust temperature"),
    ("p", "Exhaust temperature reached 41.2 degrees C, above the 38 degrees C limit, for "
          "approximately forty minutes. Inlet temperature rose to 27.8 degrees C."),
    ("h2", "2.3 PDU-B warning"),
    ("p", "PDU-B showed a steady amber LED. Load was unbalanced, with PDU-B carrying 62 percent "
          "of the total. Load was rebalanced on site."),
    ("h2", "2.4 Dust filter"),
    ("p", "The dust filter was heavily clogged, which contributed to the reduced airflow."),
    ("h1", "3 Root Cause"),
    ("p", "Fan bearing wear combined with a clogged dust filter reduced airflow through the rack."),
    ("h1", "4 Actions Taken"),
    ("p", "Fan 3 was replaced on 21 July 2026 and the new fan reached 6200 rpm. The dust filter "
          "was replaced. The status LEDs returned to green."),
    ("h1", "5 Follow-up and Unresolved Items"),
    ("p", "Re-check the fan tray after three months. The filter inspection interval was "
          "shortened to monthly. Temperature probe calibration is overdue and remains open."),
]

INC_031 = [
    ("h1", "1 Incident Summary"),
    ("p", "Incident INC-2026-031 affected the Data Hall B environment where Server Rack R-12 "
          "(ASSET-012) is installed. Date: 9 September 2026. This is a synthetic document "
          "created for an assessment exercise."),
    ("h1", "2 Description"),
    ("p", "During planned HVAC maintenance, relative humidity in Data Hall B rose to 84 percent "
          "for about fifteen minutes, above the 80 percent limit. No condensation was observed "
          "on the rack and no equipment faults occurred."),
    ("h1", "3 Resolution"),
    ("p", "A portable dehumidifier was placed in the aisle and humidity returned to 46 percent "
          "within forty minutes. The HVAC contractor adjusted the control schedule."),
    ("h1", "4 Open Items"),
    ("p", "Verify the calibration of the Data Hall B humidity sensor. Fans and temperatures were "
          "normal during the incident."),
]


def _wrap(text: str, font: fitz.Font, size: float, width: float) -> list[str]:
    lines: list[str] = []
    line = ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if font.text_length(trial, fontsize=size) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def build_pdf(path: Path, title: str, items: list[tuple[str, str]]) -> int:
    doc = fitz.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    y = TOP
    width = PAGE_W - 2 * MARGIN_X

    def new_page() -> fitz.Page:
        return doc.new_page(width=PAGE_W, height=PAGE_H)

    for kind, text in items:
        size, font, fname = {"h1": (H1, BOLD, "hebo"), "h2": (H2, BOLD, "hebo"),
                             "p": (BODY, FONT, "helv"), "b": (BODY, FONT, "helv")}[kind]
        lines = _wrap(text, font, size, width)
        lead = size * 1.45
        gap_before = {"h1": 14, "h2": 8, "p": 0, "b": 0}[kind]
        need = gap_before + lead * len(lines) + (lead if kind.startswith("h") else 4)
        if y + need > BOTTOM:
            page = new_page()
            y = TOP
        y += gap_before
        for ln in lines:
            page.insert_text((MARGIN_X, y), ln, fontname=fname, fontsize=size)
            y += lead
        y += 6 if kind in ("p", "b") else 2
    for i, p in enumerate(doc, start=1):  # header / footer on every page
        p.insert_text((MARGIN_X, 40), f"{title}  |  SYNTHETIC DOCUMENT", fontname="helv",
                      fontsize=8)
        p.insert_text((PAGE_W / 2 - 25, PAGE_H - 30), f"Page {i} of {len(doc)}", fontname="helv",
                      fontsize=8)
    doc.save(path)
    n = len(doc)
    doc.close()
    return n


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    docs = {
        "R12_Cooling_Power_Environmental_Manual.pdf": (MANUAL_TITLE, MANUAL),
        "IR-2026-0214_Quarterly_Inspection.pdf": ("Inspection Report IR-2026-0214", IR_0214),
        "IR-2026-0719_Incident_Inspection.pdf": ("Inspection Report IR-2026-0719", IR_0719),
        "INC-2026-031_Humidity_Incident.pdf": ("Incident Report INC-2026-031", INC_031),
    }
    for name, (title, items) in docs.items():
        pages = build_pdf(OUT / name, title, items)
        print(f"{name}: {pages} pages")


if __name__ == "__main__":
    main()
