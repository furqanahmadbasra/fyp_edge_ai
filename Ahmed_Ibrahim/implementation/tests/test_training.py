import torch
from torch.utils.data import DataLoader

from ternary_diagnostic.data import collate_text
from ternary_diagnostic.models import build_unimodal
from ternary_diagnostic.pipelines.tasks import RoundRobinLoader, UnimodalTask
from ternary_diagnostic.quantization import ternary_layers
from ternary_diagnostic.training import (
    EarlyStopping,
    QuantizationWarmup,
    Trainer,
    build_optimizer,
    parameter_groups,
    warmup_cosine,
)


class ToyRecords(torch.utils.data.Dataset):
    """Class c is identified by token 4 + c, so a text branch can learn it quickly."""

    def __init__(self, n: int = 64) -> None:
        self.labels = [i % 4 for i in range(n)]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict:
        label = self.labels[i]
        return {"ids": torch.tensor([4 + label, 1 + (i % 3)]), "text": "", "label": label,
                "quality": torch.zeros(6), "patient_id": f"p{i}"}


def test_trainer_learns_and_checkpoints(cfg, tmp_path):
    model = build_unimodal("text", cfg)
    loader = DataLoader(ToyRecords(), batch_size=8, shuffle=True, collate_fn=collate_text)
    task = UnimodalTask(model, cfg.loss, cfg.train)
    optimizer = build_optimizer(model, 3e-3)
    trainer = Trainer(model, task, optimizer, warmup_cosine(optimizer, 2, 80), amp=False, log_every=0)
    before = trainer.evaluate(loader)["macro_f1"]
    result = trainer.fit(loader, loader, epochs=10, checkpoint_path=tmp_path / "model.pt", patience=10)
    assert (tmp_path / "model.pt").exists()
    assert result["best"] > max(before, 0.6)


def test_quantization_warmup_switches_once(cfg):
    model = build_unimodal("text", cfg)
    warmup = QuantizationWarmup(model, fp_steps=3)
    warmup.on_step(0)
    assert not any(layer.quantize for _, layer in ternary_layers(model))
    warmup.on_step(3)
    assert all(layer.quantize for _, layer in ternary_layers(model))


def test_early_stopping():
    stopper = EarlyStopping(patience=2)
    assert stopper.step(0.5) and not stopper.step(0.4) and not stopper.should_stop
    assert not stopper.step(float("nan")) and stopper.should_stop


def test_schedule_and_weight_decay_groups(cfg):
    model = build_unimodal("text", cfg)
    groups = parameter_groups(model.named_parameters(), 0.01)
    decayed = {id(p) for p in groups[0]["params"]}
    assert id(model.encoder.embedding.weight) not in decayed and id(model.encoder.blocks[0].attn.q.weight) in decayed
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    schedule = warmup_cosine(optimizer, warmup_steps=4, total_steps=20)
    lrs = []
    for _ in range(20):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()
    assert lrs[0] < lrs[3] <= 1.0 and lrs[-1] < 0.1


def test_round_robin_alternates_and_restarts():
    loaders = {"audio": [1, 2, 3], "image": ["a"]}
    order = list(RoundRobinLoader(loaders))
    assert order == [("audio", 1), ("image", "a"), ("audio", 2), ("image", "a"), ("audio", 3), ("image", "a")]
