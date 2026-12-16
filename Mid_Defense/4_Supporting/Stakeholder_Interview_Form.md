# Stakeholder Interview Form: Requirements Review (SRS item TBD-4)

**Project:** Ternary-Diagnostic, an offline multimodal respiratory triage aid
**Purpose:** a practising clinician checks whether the requirements in the SRS v1.4 match clinical practice. The
answers go into the SRS change log (Appendix C) and close or revise TBD-4.
**Who to interview:** a medical officer at a primary or rural health unit, a general physician, or a pulmonologist,
plus at least one frontline health worker (lady health worker, dispenser or nurse) if possible.
**Time needed:** about 20 minutes.

> **Rules for the interviewer**
> - Collect opinions only. Do not collect, photograph or record any patient data.
> - Record the answers as they are given. Do not fill in an answer on anyone's behalf.
> - Leave a question blank if it was not asked. Never invent a response.
> - Get verbal consent before starting (Section A), and record it.

---

## A. Interview details

| Field | Entry |
|---|---|
| Date | |
| Interviewer (team member) | |
| Interviewee role (no name needed unless they agree) | |
| Setting (BHU / RHC / THQ / DHQ / private clinic / teaching hospital) | |
| Years in practice | |
| Consent given to use the answers in project documents (yes / no) | |
| May we name you in the acknowledgements? (yes / no) | |

**Read aloud first:** "We are final-year students building a laptop tool that suggests a respiratory diagnosis
(normal, pneumonia, COPD or other respiratory disease) from a lung-sound recording, a chest X-ray and the triage
vital signs. It works offline. It is decision support only: a health worker or doctor always decides. We would like
your view on what it should do. We will not ask about any patient."

---

## B. Inputs (FR-01 to FR-07)

| # | Question | Linked requirement | Answer |
|---|---|---|---|
| B1 | At a first-contact clinic, which of these are usually available: a stethoscope recording, a chest X-ray, a pulse oximeter, a thermometer, a blood pressure cuff? | FR-01, FR-05 | |
| B2 | Our triage record has age, sex, respiratory rate, SpO2, temperature, heart rate, systolic BP and the chief complaint. Is anything missing that you rely on, such as smoking history, duration of cough or wheeze on examination? | FR-05, FR-06 | |
| B3 | Should the tool accept a photograph of an X-ray film taken with a phone, or only digital X-ray files? | FR-04, FR-07 | |
| B4 | If a recording is noisy or an X-ray is poor, should the tool refuse it, or warn and still give a result? (Ours warns and refers.) | FR-07, FR-21 | |

## C. Output and referral (FR-11, FR-12, FR-21, NFR-06, NFR-09)

| # | Question | Linked requirement | Answer |
|---|---|---|---|
| C1 | Are four classes (normal, pneumonia, COPD, other respiratory) the right level of detail for triage? Is anything important missing, such as tuberculosis or asthma? | FR-18 | |
| C2 | When the tool is unsure, it says "refer for clinical review" with the reasons. Is that useful, or would you prefer a ranked list of likely conditions? | FR-21, FR-12 | |
| C3 | Which mistake is worse for you: missing a pneumonia, or sending a healthy patient for referral? Roughly how many unnecessary referrals would you accept to catch one more pneumonia? | NFR-04, FR-21 | |
| C4 | When the X-ray and the lung sound disagree, should the tool always refer? | FR-11 | |
| C5 | Is a confidence number (for example "pneumonia, 72 %") meaningful to a health worker, or should it be words (low / medium / high)? | FR-12, NFR-06 | |
| C6 | Is the disclaimer ("decision support only; a health worker decides; no treatment advice") clear enough? | NFR-09 | |

## D. Practical constraints (NFR-01, NFR-02, NFR-07, NFR-08, NFR-10)

| # | Question | Linked requirement | Answer |
|---|---|---|---|
| D1 | Is a result within about half a second fast enough, or does speed not matter at this scale? | NFR-02 | |
| D2 | What computer is available at the clinic, if any (laptop, old desktop, phone only)? Is there electricity and internet? | NFR-07, NFR-10, NFR-11 | |
| D3 | Is it acceptable that the tool keeps no record of patients, or would you want a log for follow-up? | NFR-08 | |
| D4 | What would stop you from trusting or using such a tool? | NFR-06, NFR-09 | |

## E. Priorities

Ask the interviewee to rank the five most important properties, from 1 (most important) to 5.

| Property | Rank |
|---|---|
| Works without internet | |
| Catches pneumonia (high sensitivity) | |
| Few unnecessary referrals | |
| Explains why (shows each input's result) | |
| Fast | |
| Runs on an old laptop | |
| Accepts any combination of inputs | |

## F. Anything else

Open comment:

---

## G. After the interview (team)

| Step | Done? |
|---|---|
| Answers typed into `Mid_Defense/4_Supporting/interviews/<date>_<role>.md` (no personal data) | |
| Each answer that changes a requirement entered in the SRS change log (`spec.py` CHANGES) with the date and "clinician interview" as the reason | |
| Priorities in Section E compared with the priorities (High, Medium, Low) in SRS Sections 4 and 5 | |
| TBD-4 updated in SRS Appendix B (closed, or what is still open) | |
