"""Local browser interface for the demonstration. Runs fully offline once gradio is installed."""

from __future__ import annotations

import argparse

from ..constants import CLASS_NAMES
from ..export import DiagnosisEngine
from ..models.text.tokenizer import COMPLAINT_TOKENS, TriageRecord

DISCLAIMER = ("Decision support for triage only. Every result must be reviewed by a health worker; "
              "the system does not prescribe treatment.")


def _number(value) -> float | None:
    return None if value in (None, "") else float(value)


def _label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def summary_text(result) -> str:
    """Plain-language summary: the decision first, then the prediction, the inputs and their quality."""
    if result.decision == "refer":
        lines = ["Decision: REFER for clinical review."] + [f"- Reason: {r}." for r in result.referral_reasons]
    else:
        lines = ["Decision: no referral rule was triggered."]
    lines += [f"Prediction: {_label(result.prediction)} (confidence {result.confidence:.2f}).",
              f"Inputs used: {', '.join(result.modalities_used)}. Time: {result.latency_ms:.0f} ms."]
    for modality, quality in result.input_quality.items():
        details = quality["issues"] + quality["notes"]
        suffix = f" ({'; '.join(details)})." if details else "."
        lines.append(f"Input quality, {modality}: {quality['status']}{suffix}")
    if result.conflict_warning:
        lines.append("WARNING: the inputs disagree with high confidence.")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def build_app(engine: DiagnosisEngine):
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError("the demonstration app needs gradio (see requirements.txt)") from exc

    def diagnose(audio_path, image, age, sex, resp_rate, spo2, temperature, heart_rate, sbp, complaints, note):
        record = TriageRecord(
            age=_number(age), sex=sex or None, resp_rate=_number(resp_rate), spo2=_number(spo2),
            temperature_c=_number(temperature), heart_rate=_number(heart_rate), sbp=_number(sbp),
            chief_complaint=note or "", complaints=tuple(complaints or ()),
        )
        try:  # an empty record produces no tokens and is treated as missing by the engine
            result = engine.diagnose(audio=audio_path, image=image, record=record)
        except ValueError as error:
            return {}, [], str(error)
        rows = [[_label(m), _label(max(p, key=p.get)), f"{max(p.values()):.2f}", f"{result.fusion_weights[m]:.2f}",
                 result.input_quality[m]["status"]] for m, p in result.branch_probabilities.items()]
        return {_label(c): p for c, p in result.probabilities.items()}, rows, summary_text(result)

    with gr.Blocks(title="Ternary-Diagnostic") as app:
        gr.Markdown("## Ternary-Diagnostic: offline respiratory triage\n" + DISCLAIMER)
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(label="Lung sound recording", type="filepath")
                image = gr.Image(label="Chest radiograph", type="numpy", image_mode="RGB")  # RGB: a photo is flagged
            with gr.Column():
                with gr.Row():
                    age = gr.Number(label="Age (years)")
                    sex = gr.Radio(["female", "male"], label="Sex")
                with gr.Row():
                    resp_rate = gr.Number(label="Respiratory rate (/min)")
                    spo2 = gr.Number(label="SpO2 (%)")
                    temperature = gr.Number(label="Temperature (°C)")
                with gr.Row():
                    heart_rate = gr.Number(label="Heart rate (/min)")
                    sbp = gr.Number(label="Systolic BP (mmHg)")
                complaints = gr.CheckboxGroup(list(COMPLAINT_TOKENS), label="Complaints and danger signs")
                note = gr.Textbox(label="Chief complaint (free text, optional)")
        button = gr.Button("Diagnose", variant="primary")
        probabilities = gr.Label(label="Class probabilities", num_top_classes=len(CLASS_NAMES))
        evidence = gr.Dataframe(headers=["Input", "Branch prediction", "Confidence", "Fusion weight", "Input quality"],
                                label="Evidence from each input")
        summary = gr.Textbox(label="Summary", lines=8)
        button.click(diagnose, [audio, image, age, sex, resp_rate, spo2, temperature, heart_rate, sbp, complaints,
                                note], [probabilities, evidence, summary])
    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Launch the local Ternary-Diagnostic interface")
    parser.add_argument("--package", default=None, help="exported model package (.pt)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--members", action="store_true",
                        help="use the members' pipelines (Furqan's audio, Hassaan's radiograph); --package then "
                             "supplies the triage-record branch")
    parser.add_argument("--audio-checkpoint", default=None)
    parser.add_argument("--image-checkpoint", default=None)
    args = parser.parse_args(argv)
    if args.members:
        from ..export.members import MemberPipelineEngine

        engine = MemberPipelineEngine.from_checkpoints(args.audio_checkpoint, args.image_checkpoint, args.package)
    elif args.package:
        engine = DiagnosisEngine.from_package(args.package)
    else:
        parser.error("--package is required (or --members with member checkpoints)")
    build_app(engine).launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
