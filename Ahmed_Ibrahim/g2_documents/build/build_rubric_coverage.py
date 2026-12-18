"""Rubric Coverage Matrix: for every criterion of the FYDP Mid Defence rubric and of the Proposal Defence rubric, what
the top levels ask for, where the evidence is (document section, table or figure, and main slide), and its status.

    python build_rubric_coverage.py   # Mid_Defense/1_Documents/Ternary_Diagnostic_Rubric_Coverage_v1.0.docx

Section, table and figure numbers refer to the v1.4 documents (SRS, SDS, Test Plan, Baseline Verification and MVS
Report) and the Literature-to-Design Study v1.0; slide numbers to the 20 talk slides of the Mid Defense deck (no backup slides; a dash means the evidence is in the documents only).
Statuses are stated honestly: "Shown" means the evidence exists today; "Partly" and "On the day" say what is missing.
"""

from __future__ import annotations

from docgen import Doc, _shade
from spec import N_TESTS

VERSION = "1.0"
STATUS = {"Shown": "C6EFCE", "Partly": "FFF2CC", "On the day": "DDEBF7"}

SRS, SDS, TP, MVS, LIT = "SRS", "SDS", "Test Plan", "MVS Report", "Literature-to-Design"

# (what the rubric asks, evidence, slides, status)
MID = [
    ("1. Formal / Non-Formal Requirements Specification (GA-3)", [
        ("Clear functional requirements, distinguished from non-functional ones",
         f"{SRS} 4 (FR-01 to FR-24, Table 5) and 5 (NFR-01 to NFR-13, Tables 6 to 9)", "4", "Shown"),
        ("Requirements are measurable", f"Every non-functional requirement has a numeric target ({SRS} 5); measured "
         f"values in {TP} 6", "4", "Shown"),
        ("Requirements are prioritised", f"Priority of every requirement ({SRS} Table 5 and Tables 6 to 9)", "4", "Shown"),
        ("Requirements derived from stakeholder input", f"{SRS} 2.3, Table 3 maps each stakeholder to the requirements it "
         "produced. The input comes from WHO IMCI and the TIMCI study and from the literature; an interview with a "
         "practising clinician is still open (TBD-4, form in 4_Supporting)", "4", "Partly"),
        ("Project constraints (security, privacy, legal, ethical) validated", f"{SRS} 6.2, Table 11: each constraint with "
         "the automated test or review that checks it, and its result", "12", "Shown"),
        ("Change log maintained since the Proposal Defense", f"{SRS} Appendix C, Table 16: 23 dated changes with reasons "
         "and affected requirements", "5", "Shown"),
    ]),
    ("2. Architecture & System Design (GA-4)", [
        ("Architecture diagram with defined components and interfaces", f"{SDS} 3.1 (Figure 2), 3.2 (Table 3), 6.1 "
         "(Table 15, branch interface contract)", "6", "Shown"),
        ("Detailed design: data model, sequence and class diagrams", f"{SDS} 4.1 class diagram (Figure 5), 4.2 data model "
         "(Figure 6), 5.1 sequence of one diagnosis (Figure 7); activity, state and data-flow models in 5.8 to 5.10", "6",
         "Shown"),
        ("Design consistent with the requirements", f"{SDS} 2.3 (Table 2, requirements apportioned to increments)", "6",
         "Shown"),
        ("Key decisions justified against alternatives", f"{SDS} 8, Table 19 (15 decisions, each with alternatives, "
         "reason and requirements)", "7", "Shown"),
        ("Requirements mapped to components", f"{SDS} 9, Table 20", "6", "Shown"),
        ("Non-functional requirements addressed in the design", f"{SDS} 7, Table 18; measured on the edge device in 5.6 "
         "(Table 9)", "9", "Shown"),
        ("Design matches the MVS", f"{SDS} 10, Table 21", "11", "Shown"),
    ]),
    ("3. Test Strategy & Traceability (GA-4)", [
        ("Test levels defined", f"{TP} 2.1, Table 3: unit, integration, system, evaluation", "10", "Shown"),
        ("Test cases for core functionality, each linked to a requirement ID", f"{TP} 5.1, Table 6 (41 test cases in "
         "Tables 6 to 8)", "10", "Shown"),
        ("Test cases for non-functional requirements", f"{TP} 5.2, Table 7", "9, 10", "Shown"),
        ("Tests executed with results recorded", f"{TP} 6: {N_TESTS} automated tests, 0 failures (17 Dec 2026), size, "
         "latency, edge footprint and evaluation results (Tables 9 to 21)", "10", "Shown"),
        ("Pass/fail criteria", f"{TP} 3", "10", "Shown"),
        ("Requirement-to-test coverage matrix", f"{TP} 7, Table 22 and Figure 5", "10", "Shown"),
        ("Defects tracked and fixed", f"{TP} 8, Table 23: 18 defects, 12 fixed, 1 mitigated, 1 investigated, 4 open and "
         "named", "10", "Shown"),
    ]),
    ("4. MVS & Technical Feasibility (GA-4)", [
        ("MVS runs the core use case end to end with realistic, not hard-coded, inputs", f"{MVS} 4.1 to 4.3 (Table 4); "
         f"interface test TC-S01, 8 of 8 ({TP} 6.4); the three trained models run in the engine (TC-S06). On the day the "
         "demonstration must use real test-split files", "11", "On the day"),
        ("The riskiest technical component is implemented and shown to work", f"{MVS} 2.3 (Table 2): the 1.58-bit audio "
         "state-space student reaches 0.678 macro-F1 against 0.672 for its FP32 teacher; the ternary text student is "
         "within 1.1 points of its teacher", "8, 11", "Shown"),
        ("Remaining technical risks identified with a tested fallback", f"{MVS} 4.4, Table 5; {SDS} 11, Table 22", "12",
         "Shown"),
    ]),
    ("5. Project Progress & Individual Contribution (GA-6)", [
        ("Timeline and role division", f"{MVS} 6.1 (Table 6) and 6.2 (Table 7)", "13, 14", "Shown"),
        ("Dated milestones tracked in a tool", "Milestones dated by semester week; action items with owners and dates in "
         "Mid_Defense/4_Supporting/PROJECT_TRACKER.md on GitHub. Tracking is in the repository, not yet in GitHub Issues",
         "13", "Partly"),
        ("Each student's contribution evidenced (commits or tasks)", f"{MVS} 6.2, Table 7: commits per member from the "
         "shared repository and the milestones each member delivered", "14", "Shown"),
        ("Planned against completed work", f"{MVS} 6.1, Table 6", "13", "Shown"),
        ("Workload balanced", "Each member leads one branch and delivered its teacher and ternary student; commit counts "
         f"differ, so {MVS} 6.2 also gives the size of the work", "14", "Shown"),
        ("Student can explain other members' modules", "Pipeline deep dives for all three branches (3_Deep_Dives) used "
         "for preparation; judged in the questions", "14", "On the day"),
        ("Re-planning with contingencies", f"{MVS} 6.3, Table 8", "13", "Shown"),
        ("Evidence of team coordination, e.g. code reviews", f"{MVS} 6.3: cross-member reviews found D-10, D-11, D-16 and "
         "D-17; Furqan's audit of the documents. Pull-request reviews are planned for Semester 8", "14", "Partly"),
    ]),
    ("6. Technical Documentation Quality (GA-7)", [
        ("Well-structured, readable, consistent formatting", "All five documents follow the SEECS templates (the SRS "
         "follows IEEE 830), with contents, lists of figures and tables", "15", "Shown"),
        ("Diagrams labelled and referenced in the text", "Every figure and table is numbered, captioned and referred to",
         "15", "Shown"),
        ("Consistent terminology across requirements, design and test documents", f"{SRS} Appendix A (glossary); one "
         "requirement ID set and one class order in all documents, checked by script", "15", "Shown"),
        ("Sources cited", "Numbered references in every document; every listed reference is cited", "15", "Shown"),
        ("Version history maintained", "Revision history table at the front of every document", "15", "Shown"),
        ("Documents reviewed", "Reviewed By table in every document; signatures of the advisor and co-advisor pending",
         "-", "Partly"),
    ]),
]

PD = [
    ("1. Understanding of the Problem Domain (GA-2)", [
        ("Clear, accurate understanding of domain, stakeholders and constraints", f"{SRS} 2 (context, user classes, "
         "stakeholders, operating environment)", "2", "Shown"),
        ("Awareness of edge cases and current standards and practice", "WHO IMCI and TIMCI; input-quality rules and "
         f"referral ({SDS} 5.11, Table 14); evaluation by patient against leakage ({SDS} 5.7)", "2, 12", "Shown"),
    ]),
    ("2. Preliminary Literature Review (GA-3)", [
        ("Good range of relevant, recent sources; gaps in existing work identified", f"{SRS} 7.1 to 7.6", "2, backup",
         "Shown"),
        ("Sources compared; proposed work positioned against the state of the art", f"{SRS} 7.7, Table 14; {LIT} Study "
         "(Tables 2 to 9: the paper behind every pipeline step and the alternatives compared)", "2", "Shown"),
    ]),
    ("3. Problem Identification, Objectives and Scope (GA-3)", [
        ("Well-defined problem with clear, scoped objectives", f"{SRS} 1.4 (scope) and 6.3 (Table 12, objectives and the "
         "requirements that serve them)", "2, 3", "Shown"),
        ("Significance and impact justified", "Burden of pneumonia and COPD and the rural setting, with sources", "2",
         "Shown"),
        ("Measurable success criteria", "Pass marks of RQ1 and RQ2; numeric targets of the non-functional requirements",
         "3, 4", "Shown"),
    ]),
    ("4. Validity and Novelty of the Proposed Solution (GA-4)", [
        ("Novelty claimed and compared with existing approaches", f"{SRS} 7.7, Table 14: no existing system combines the "
         "three inputs, 1.58-bit weights and any subset of inputs", "2", "Shown"),
        ("Validity supported by evidence", f"{TP} 6.3: ternary students within 1.1 macro-F1 points of their teachers; X-ray "
         "on one seed with an open dataset shortcut (D-11)", "8", "Shown"),
    ]),
    ("5. Professional and Societal Considerations (GA-8)", [
        ("Specific factors (privacy, safety, sustainability, accessibility)", f"{SRS} 5.2 and 5.3 (safety and security "
         f"requirements), 6.2 (legal and ethical), 6.4 (Table 13, SDGs 3, 9 and 10)", "12", "Shown"),
        ("How the design addresses them", f"{SDS} 7, Table 18 (NFR-07 to NFR-09); each constraint checked ({SRS} "
         "Table 11)", "12", "Shown"),
    ]),
    ("6. Selection and Justification of Tools and Technologies (GA-5)", [
        ("Tools justified against project requirements", f"{SDS} 8, Table 19 (plain PyTorch on the CPU, own 2-bit "
         f"package, local Gradio interface); test tools in {TP} 2.3, Table 4", "7", "Shown"),
        ("Alternatives considered and trade-offs compared", f"{SDS} 8, Table 19 (official Mamba CUDA kernels, ONNX, a web "
         "service, among others)", "7", "Shown"),
    ]),
    ("7. Presentation and Communication (GA-7)", [
        ("Clear, organised, confident delivery; articulate answers", "20 talk slides in the team's final order, with timed "
         "speaker notes, and one reference slide", "1-20", "On the day"),
    ]),
    ("8. Project Planning and Organisation (GA-6)", [
        ("Clear timeline with milestones; roles distributed; tool-based tracking", f"{MVS} 6.1 and 6.2; milestones M1 to M7 "
         "with weeks and owners; tracker on GitHub", "13, 14", "Shown"),
        ("Contingency plans for delays and dependencies", f"{MVS} 6.3, Table 8; averaging as the fallback fusion", "13",
         "Shown"),
    ]),
    ("9. Risk Analysis and Mitigation (GA-4)", [
        ("Well-reasoned risk analysis with specific mitigation", f"{SDS} 11 (Table 22); {MVS} 4.4 (Table 5); testing risks "
         f"in {TP} 9 (Table 25)", "12", "Shown"),
        ("Risks prioritised by likelihood and impact, with actionable plans", "Slide 12 rates each risk by likelihood and "
         "impact (17 Dec 2026), each with a tested fallback", "12", "Shown"),
    ]),
    ("10. Document Quality and Presentation (GA-7)", [
        ("Well-structured, clear writing; tables and figures captioned; consistent citations", "As Mid Defense criterion 6",
         "15", "Shown"),
    ]),
]

# Deck restructured 17 Dec to the evaluators' order (20 slides); old main-slide numbers map to the new ones.
_REMAP = {"1": "1", "2": "2", "3": "3", "4": "11", "5": "-", "6": "4", "7": "8", "8": "9", "9": "10", "10": "12",
          "11": "13", "12": "16", "13": "18", "14": "19", "15": "-"}
_EXTRA = {"Timeline and role division": "17", "Dated milestones tracked in a tool": "17",
          "Each student's contribution evidenced (commits or tasks)": "17", "Planned against completed work": "17",
          "Clear timeline with milestones; roles distributed; tool-based tracking": "17",
          "Detailed design: data model, sequence and class diagrams": "5, 6, 7",
          "The riskiest technical component is implemented and shown to work": "5, 14",
          "Re-planning with contingencies": "15",
          "Key decisions justified against alternatives": "5.5"}
# 19 Dec: lung-sound architecture comparison inserted as slide 6; later slides move up by one ("5.5" marks the new slide).
_SHIFT = lambda v: "6" if v == "5.5" else (str(int(v) + 1) if v.isdigit() and int(v) >= 6 else v)


def _remap(row):
    what, ev, sl, st = row
    if sl not in ("-", "1-15", "1-17", "1-18", "1-19", "1-20"):
        sl = ", ".join(_REMAP.get(x.strip(), x.strip()) for x in sl.split(","))
    if what in _EXTRA:
        sl = _EXTRA[what] + ", " + sl
    if sl not in ("1-15", "1-17", "1-18", "1-19", "1-20"):
        seen = []
        for x in sl.replace(" ", "").split(","):
            if x and x not in ("-", "backup") and x not in seen:
                seen.append(x)
        seen = [_SHIFT(x) for x in seen]
        sl = ", ".join(sorted(seen, key=lambda v: (not v.isdigit(), int(v) if v.isdigit() else 0, v))) or "-"
    return (what, ev.replace("Slide 12 rates", "Slide 17 rates"), sl, st)


MID = [(n, [_remap(r) for r in rows]) for n, rows in MID]
PD = [(n, [_remap(r) for r in rows]) for n, rows in PD]

OPEN = [
    ("Clinician interview (TBD-4)", "Strengthens Mid Defense criterion 1 (stakeholder input). Interview form ready in "
     "Mid_Defense/4_Supporting/Stakeholder_Interview_Form.md."),
    ("Advisor signatures", "The Reviewed By tables in the documents await the advisor and co-advisor."),
    ("Live demonstration inputs", "Use real test-split files (a lung-sound recording, a chest X-ray, an NHAMCS record), "
     "not synthetic ones; repeat once with Wi-Fi off."),
    ("Open results, stated in the documents", "D-11 X-ray dataset shortcut; NFR-04 text pneumonia recall inconclusive "
     "(p = 0.078); NFR-05 learned fusion in Semester 8; X-ray result on one seed."),
    ("Tracking and reviews", "Milestones and action items are tracked in the repository; GitHub Issues and pull-request "
     "reviews are planned for Semester 8."),
]


def shade_status(t, col: int) -> None:
    for row in t.rows[1:]:
        cell = row.cells[col]
        colour = STATUS.get(cell.text.strip())
        if colour:
            _shade(cell, colour)


_TABLE_NO = [1]   # Table 1 is the status table


def criterion_tables(doc: Doc, rubric, label: str, sec: int) -> None:
    for i, (name, rows) in enumerate(rubric, 1):
        title = name.split(". ", 1)[1]
        short = title.split(" (")[0]
        _TABLE_NO[0] += 1
        doc.h2(f"{sec}.{i} Criterion {i}: {title}")
        doc.p(f"Table {_TABLE_NO[0]} lists what the {label} rubric asks for under {short.lower()}, where the evidence "
              "is and its status.")
        doc.table(["What the rubric asks for", "Where the evidence is", "Slide", "Status"],
                  [list(r) for r in rows], widths=[4.6, 8.0, 1.4, 2.0], caption=f"{label} criterion {i}: {short}",
                  size=9)
        shade_status(doc.d.tables[-1], 3)


doc = Doc("RUB", "Rubric Coverage Matrix", version=VERSION)
doc.contents()
doc.revision_history([
    ["Team Ternary-Diagnostic", "2026-12-17", "First version: every criterion of the Mid Defence rubric and of the "
     "Proposal Defence rubric, with the evidence in the v1.4 documents and the main slides, and its status.", VERSION],
])
doc.review_table()
doc.start_body()

doc.h1("1. Purpose")
doc.p("This matrix lets the evaluation committee find, for every criterion, the evidence behind our claims. It covers "
      "the six criteria of the FYDP Mid Defence Evaluation Rubrics and, because the same committee evaluates the Mid "
      "Defense, the ten criteria of the Proposal Defence Evaluation Rubrics, as published in the SEECS FYDP Evaluation "
      "Rubrics. For each criterion it lists what the higher levels ask for, where the evidence is (document section, "
      "table or figure) and the main slide that shows it.")
doc.p("Documents: Software Requirements Specification and Literature Review v1.4 (SRS), System Design Specification "
      "v1.4 (SDS), Test Plan v1.4, Baseline Verification and MVS Report v1.4 (MVS Report), and the Literature-to-Design "
      "Study v1.0. Slides: the 20 talk slides of the Mid Defense presentation, in the team's final order; there are no backup slides, so a dash means the evidence is in the documents only.")
doc.table(["Status", "Meaning"], [
    ["Shown", "The evidence exists today in the documents, the repository or the slides."],
    ["Partly", "Part of what the level asks for is shown; the missing part is named in the same row and in Section 4."],
    ["On the day", "Judged during the defense: the live demonstration or the answers to questions."],
], widths=[3.0, 13.0], caption="Status values", size=9.5)
shade_status(doc.d.tables[-1], 0)
doc.p("Table 1 explains the status values used in the tables that follow.")

doc.h1("2. Mid Defence Rubric")
criterion_tables(doc, MID, "Mid Defence", 2)
doc.h1("3. Proposal Defence Rubric, Carried Forward")
doc.p("The Proposal Defence criteria were assessed at the Proposal Defense. They are listed here because the same "
      "committee evaluates the Mid Defense and the work since then extends each of them.")
criterion_tables(doc, PD, "Proposal Defence", 3)

doc.h1("4. Open Items, Stated Plainly")
doc.p(f"Table {_TABLE_NO[0] + 1} lists what is not yet complete, so that no claim in this matrix goes beyond the evidence.")
doc.table(["Item", "What remains"], [list(r) for r in OPEN], widths=[4.0, 12.0],
          caption="Items that are not yet complete", size=9.5)

doc.ai_disclosure("Appendix A:")
print(doc.save(f"Ternary_Diagnostic_Rubric_Coverage_v{VERSION}.docx"))
