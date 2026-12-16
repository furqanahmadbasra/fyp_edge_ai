"""Command line: python -m ternary_diagnostic <command> [options]

    train      run one or more training phases (or all of them)
    cohort     extract the triage cohort (MIMIC-IV-ED and/or NHAMCS) to a CSV file
    compare    compare finished runs by validation macro-F1
    size       print the parameter and storage report (no data needed)
    benchmark  CPU latency of one patient with all three inputs
    diagnose   diagnose one patient from files with an exported package
    app        launch the local browser interface
"""

from __future__ import annotations

import argparse
import json
import sys

from .config import load_config


def _config(args):
    return load_config(args.config, args.set)


def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="YAML or JSON configuration file")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override one configuration value (repeatable)")


def cmd_train(args) -> None:
    from .pipelines import PHASES, RunContext, run_pipeline

    phases = PHASES if args.phase == ["all"] else args.phase
    unknown = set(phases) - set(PHASES)
    if unknown:
        raise SystemExit(f"unknown phase(s) {sorted(unknown)}; choose from {', '.join(PHASES)} or 'all'")
    ctx = RunContext.create(_config(args))
    run_pipeline(ctx, phases, args.modality or None)


def cmd_cohort(args) -> None:
    import pandas as pd

    from .data import build_mimic_ed_cohort, build_nhamcs_cohort, cohort_summary

    if not (args.mimic_ed_root or args.nhamcs_root):
        raise SystemExit("give --mimic-ed-root and/or --nhamcs-root")
    parts = []
    if args.mimic_ed_root:
        parts.append(build_mimic_ed_cohort(args.mimic_ed_root, args.patients_csv))
    if args.nhamcs_root:
        parts.append(build_nhamcs_cohort(args.nhamcs_root))
    frame = pd.concat(parts, ignore_index=True)
    frame.to_csv(args.out, index=False)
    print(f"cohort written to {args.out}")
    print(json.dumps(cohort_summary(frame), indent=2))


def cmd_compare(args) -> None:
    from .reporting import compare_runs, format_table

    print(format_table(compare_runs(args.runs, args.stage, args.modality)))


def cmd_size(args) -> None:
    from .models import TernaryDiagnostic, system_size_report

    report = system_size_report(TernaryDiagnostic(_config(args)))
    print(report.to_table())
    total = report.total()
    print(f"\ncompression vs FP32: {total.fp32_bytes / total.deployed_bytes:.1f}x")
    if args.package:
        from .export import export_package

        cfg = _config(args)
        info = export_package(TernaryDiagnostic(cfg), cfg, args.package)
        print(f"package with random weights: {info['file_bytes'] / 1e6:.2f} MB on disk ({args.package})")


def cmd_benchmark(args) -> None:
    import torch

    from .evaluation import measure_latency
    from .export import load_package
    from .models import TernaryDiagnostic
    from .pipelines.evaluation import example_batch
    from .quantization import freeze_ternary

    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = _config(args)
    if args.package:
        model = load_package(args.package)
        cfg = model.cfg
    else:
        model = TernaryDiagnostic(cfg).eval()
        freeze_ternary(model)
    batch = example_batch(cfg)
    stats = measure_latency(lambda: model(batch), runs=args.runs, warmup=min(20, args.runs))
    print(json.dumps({"threads": torch.get_num_threads(), **stats.as_dict()}, indent=2))


def _engine(args):
    """The engine package, or with --members the members' own audio and radiograph pipelines (export/members.py);
    then --package, if given, supplies the triage-record branch."""
    from .export import DiagnosisEngine

    if getattr(args, "members", False):
        from .export.members import MemberPipelineEngine

        return MemberPipelineEngine.from_checkpoints(args.audio_checkpoint, args.image_checkpoint, args.package)
    if args.package is None:
        raise SystemExit("--package is required (or --members with member checkpoints)")
    return DiagnosisEngine.from_package(args.package)


def _add_member_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--members", action="store_true",
                        help="use the members' pipelines: Furqan's audio predictor and Hassaan's radiograph pipeline")
    parser.add_argument("--audio-checkpoint", default=None, help="with --members: Furqan's packed ternary file")
    parser.add_argument("--image-checkpoint", default=None, help="with --members: Hassaan's image checkpoint")


def cmd_diagnose(args) -> None:
    from .models.text.tokenizer import TriageRecord

    engine = _engine(args)
    fields = (args.age, args.sex, args.resp_rate, args.spo2, args.temperature, args.heart_rate, args.sbp)
    record = None
    if any(v is not None for v in fields) or args.complaint:
        record = TriageRecord(age=args.age, sex=args.sex, resp_rate=args.resp_rate, spo2=args.spo2,
                              temperature_c=args.temperature, heart_rate=args.heart_rate, sbp=args.sbp,
                              chief_complaint=args.complaint or "")
    result = engine.diagnose(audio=args.audio, image=args.image, record=record)
    print(json.dumps(result.as_dict(), indent=2))


def cmd_app(args) -> None:
    from .app.gradio_app import main

    argv = ["--port", str(args.port)]
    if args.package:
        argv += ["--package", args.package]
    if args.members:
        argv += ["--members"]
        argv += ["--audio-checkpoint", args.audio_checkpoint] if args.audio_checkpoint else []
        argv += ["--image-checkpoint", args.image_checkpoint] if args.image_checkpoint else []
    main(argv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ternary_diagnostic", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="run training phases")
    _add_config_arguments(train)
    train.add_argument("--phase", nargs="+", default=["all"], help="phases to run, in order, or 'all'")
    train.add_argument("--modality", nargs="+", choices=["audio", "image", "text"],
                       help="restrict the unimodal phases (teachers, students) to these modalities")
    train.set_defaults(func=cmd_train)

    cohort = sub.add_parser("cohort", help="extract the triage cohort (MIMIC-IV-ED and/or NHAMCS)")
    cohort.add_argument("--mimic-ed-root", default=None, help="MIMIC-IV-ED folder (credentialed, or the open demo)")
    cohort.add_argument("--nhamcs-root", default=None, help="folder with NHAMCS edYYYY.zip files (open, CDC)")
    cohort.add_argument("--patients-csv", default=None, help="MIMIC-IV hosp/patients.csv(.gz) for age")
    cohort.add_argument("--out", required=True)
    cohort.set_defaults(func=cmd_cohort)

    compare = sub.add_parser("compare", help="compare finished runs by validation macro-F1")
    compare.add_argument("runs", nargs="+", help="run directories (each holds reports/<stage>_<modality>.json)")
    compare.add_argument("--stage", choices=["teacher", "student"], default="student")
    compare.add_argument("--modality", choices=["audio", "image", "text"], default="text")
    compare.set_defaults(func=cmd_compare)

    size = sub.add_parser("size", help="parameter and storage report")
    _add_config_arguments(size)
    size.add_argument("--package", default=None, help="also write a package with random weights here")
    size.set_defaults(func=cmd_size)

    bench = sub.add_parser("benchmark", help="CPU latency per patient")
    _add_config_arguments(bench)
    bench.add_argument("--package", default=None, help="exported package (default: random weights)")
    bench.add_argument("--runs", type=int, default=1000)
    bench.add_argument("--threads", type=int, default=0)
    bench.set_defaults(func=cmd_benchmark)

    diagnose = sub.add_parser("diagnose", help="diagnose one patient")
    diagnose.add_argument("--package", default=None, help="exported model package (.pt)")
    _add_member_arguments(diagnose)
    diagnose.add_argument("--audio", default=None)
    diagnose.add_argument("--image", default=None)
    diagnose.add_argument("--age", type=float)
    diagnose.add_argument("--sex", choices=["female", "male"])
    diagnose.add_argument("--resp-rate", type=float)
    diagnose.add_argument("--spo2", type=float)
    diagnose.add_argument("--temperature", type=float, help="degrees Celsius (Fahrenheit is converted)")
    diagnose.add_argument("--heart-rate", type=float)
    diagnose.add_argument("--sbp", type=float)
    diagnose.add_argument("--complaint", default=None, help="chief complaint text, e.g. 'cough, fever, SOB'")
    diagnose.set_defaults(func=cmd_diagnose)

    app = sub.add_parser("app", help="launch the local interface")
    app.add_argument("--package", default=None)
    _add_member_arguments(app)
    app.add_argument("--port", type=int, default=7860)
    app.set_defaults(func=cmd_app)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
