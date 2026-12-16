import logging
import sys
from collections import defaultdict
from pathlib import Path


def get_logger(name: str = "ternary_diagnostic", log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(fmt)
        logger.addHandler(stream)
        logger.propagate = False
    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == path.resolve() for h in logger.handlers):
            handler = logging.FileHandler(path, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
            logger.addHandler(handler)
    return logger


class MetricTracker:
    """Keeps sample-weighted running averages of scalar metrics."""

    def __init__(self) -> None:
        self._sum: dict[str, float] = defaultdict(float)
        self._count: dict[str, int] = defaultdict(int)

    def update(self, values: dict[str, float], n: int = 1) -> None:
        for key, value in values.items():
            self._sum[key] += float(value) * n
            self._count[key] += n

    def averages(self) -> dict[str, float]:
        return {key: self._sum[key] / max(self._count[key], 1) for key in self._sum}

    def reset(self) -> None:
        self._sum.clear()
        self._count.clear()

    def format(self) -> str:
        return "  ".join(f"{k}={v:.4f}" for k, v in sorted(self.averages().items()))
