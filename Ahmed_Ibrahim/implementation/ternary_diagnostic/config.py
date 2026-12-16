"""Typed experiment configuration, loadable from YAML or JSON with dotted-key overrides."""

from __future__ import annotations

import json
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class QuantConfig:
    enabled: bool = True
    activation_bits: int = 8
    eps: float = 1e-5
    fp_warmup_steps: int = 500


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    window_seconds: float = 5.0
    window_overlap: float = 0.5
    sinc_filters: int = 80
    sinc_kernel: int = 251
    sinc_stride: int = 10
    sinc_min_low_hz: float = 50.0
    sinc_min_band_hz: float = 50.0
    cnn_channels: tuple[int, ...] = (96, 128, 192)
    cnn_kernels: tuple[tuple[int, int], ...] = ((7, 5), (5, 3), (3, 3))
    d_model: int = 256
    ssm_blocks: int = 4
    ssm_variant: str = "mamba3"
    d_state: int = 16
    expand: int = 2
    head_dim: int = 64
    d_conv: int = 4
    chunk_size: int = 64
    bidirectional: bool = True
    pool_hidden: int = 64
    embed_dim: int = 256
    bandpass_low_hz: float = 0.0    # common band for every source (0 / 0 = off); removes bandwidth differences between
    bandpass_high_hz: float = 0.0   # datasets, which a raw-waveform model can otherwise use to recognise the dataset
    max_windows: int = 0            # inference: at most this many 5 s windows per recording (0 = all); bounds latency
    dt_bc_precision: str = "ternary"  # "int8": the SSM's step-size, B and C projections stay INT8, the rest ternary
    adversarial_source_weight: float = 0.0  # >0: gradient-reversal head that removes dataset identity from the embedding
    num_sources: int = 4            # number of audio datasets (size of that head)

    @property
    def window_samples(self) -> int:
        return int(round(self.window_seconds * self.sample_rate))


@dataclass
class ImageConfig:
    image_size: int = 224
    patch_size: int = 16
    in_channels: int = 1
    dim: int = 192
    depth: int = 8
    heads: int = 3
    mlp_ratio: float = 4.0
    embed_dim: int = 256
    dropout: float = 0.0
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    bias: bool = False              # biases in the attention and MLP layers (needed to load DeiT's biases)
    pretrained: str = ""            # "" = random start; "deit_tiny" = ImageNet DeiT-Tiny weights (needs timm)
    pretrain_epochs: int = 0        # >0: pre-train the teacher on ChestX-ray14's 14 findings first (phase `pretrain`)
    cxr14_max_images: int = 0       # 0 = use every ChestX-ray14 image found; otherwise a class-balanced cap
    kermany_max_images: int = 0     # same for the paediatric set


@dataclass
class TextConfig:
    vocab_size: int = 32
    max_tokens: int = 16
    dim: int = 256
    depth: int = 6
    heads: int = 4
    ffn_dim: int = 512
    embed_dim: int = 256
    dropout: float = 0.1
    teacher_name: str = "emilyalsentzer/Bio_ClinicalBERT"
    teacher_max_length: int = 96
    layer_ratio: int = 2
    field_dropout: float = 0.15
    extra_train_years: tuple[int, ...] = (2016, 2017)
    token_scheme: str = "v1"
    require_respiratory_complaint: bool = True
    covid_as_other: bool = True


@dataclass
class FusionConfig:
    dim: int = 256
    adapter_hidden: int = 384
    head_hidden: int = 128
    head_dropout: float = 0.1
    quality_features: int = 6
    reliability_hidden: int = 64
    prototype_temperature: float = 0.1
    beta: float = 0.5
    conflict_threshold: float = 0.7
    modality_dropout: float = 0.4
    conflict_set_prob: float = 0.15


@dataclass
class LossConfig:
    kd_temperature: float = 2.0
    kd_weight: float = 1.0
    feature_weight: float = 0.5
    layer_loss: str = "sum"
    proto_weight: float = 0.5
    aux_weight: float = 0.5
    var_weight: float = 0.04
    cov_weight: float = 0.04
    cycle_weight: float = 0.5
    label_smoothing: float = 0.05
    pneumonia_weight: float = 1.0   # text student: weight of the pneumonia class in the label loss (1.0 = off)


@dataclass
class TrainConfig:
    seed: int = 42
    device: str = "auto"
    amp: bool = True
    batch_size: int = 32
    num_workers: int = 2
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_clip: float = 1.0
    patience: int = 6
    log_every: int = 50
    balanced_sampling: bool = True
    mixup_alpha: float = 0.2
    mixup_prob: float = 0.5
    epochs_teacher: int = 30
    epochs_student: int = 30
    epochs_alignment: int = 15
    epochs_fusion: int = 10
    epochs_finetune: int = 3
    lr_finetune: float = 2e-5
    text_teacher_lr: float = 2e-5
    text_teacher_epochs: int = 4
    pseudo_sets_per_epoch: int = 20000


@dataclass
class PathsConfig:
    icbhi_root: str = ""
    kauh_root: str = ""
    cxr14_root: str = ""
    kermany_root: str = ""
    mimic_ed_root: str = ""
    mimic_patients_csv: str = ""
    nhamcs_root: str = ""
    cohort_csv: str = ""
    audio_chunks_csv: str = ""   # metadata.csv of the preprocessed 5 s chunks (see data/audio_chunks.py)
    audio_chunks_dir: str = ""   # folder holding the train / validation / test chunk folders
    output_dir: str = "runs"


@dataclass
class RuntimeConfig:
    """When the offline engine answers and when it refers the case (export/runtime.py).

    refer_below: refer when the top fused probability is below this value. 0 switches the rule off. It must be
        chosen on validation data for the inputs the package can actually use (see tools/build_demo_package.py).
    refer_below_source: where refer_below came from, reported with every referral.
    refer_on_conflict: refer when confident branches disagree (the conflict warning).
    refer_on_poor_input: refer when any input fails its quality check (export/input_quality.py).
    """
    refer_below: float = 0.0
    refer_below_source: str = ""
    refer_on_conflict: bool = True
    refer_on_poor_input: bool = True


@dataclass
class ExperimentConfig:
    quant: QuantConfig = field(default_factory=QuantConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    image: ImageConfig = field(default_factory=ImageConfig)
    text: TextConfig = field(default_factory=TextConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def _coerce(value: Any, annotation: Any) -> Any:
    origin = typing.get_origin(annotation)
    if origin is tuple and isinstance(value, (list, tuple)):
        args = typing.get_args(annotation)
        inner = args[0] if args else Any
        return tuple(_coerce(v, inner) for v in value)
    if annotation is float and isinstance(value, int):
        return float(value)
    return value


def _from_dict(cls: type, data: dict[str, Any]) -> Any:
    hints = typing.get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise KeyError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        hint = hints[f.name]
        value = data[f.name]
        kwargs[f.name] = _from_dict(hint, value) if is_dataclass(hint) else _coerce(value, hint)
    return cls(**kwargs)


def _read_mapping(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_load(text) or {}
    return json.loads(text)


def _parse_scalar(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Applies `section.key=value` overrides (values parsed as JSON when possible)."""
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        *parents, leaf = key.strip().split(".")
        node = data
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = _parse_scalar(raw.strip())
    return data


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> ExperimentConfig:
    data: dict[str, Any] = _read_mapping(Path(path)) if path else {}
    if overrides:
        data = apply_overrides(data, overrides)
    return _from_dict(ExperimentConfig, data)


def config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    return asdict(cfg)


def config_from_dict(data: dict[str, Any]) -> ExperimentConfig:
    return _from_dict(ExperimentConfig, data)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = config_to_dict(cfg)
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    else:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
