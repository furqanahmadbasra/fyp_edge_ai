"""Steps 1 to 6 wired together for one image. Requires PyTorch.

    python pipeline.py --checkpoint checkpoints/image_best.pt path/to/xray.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from common import OTHERS
from step1_input.input import load_gray
from step2_quality.quality import quality_flags
from step3_preprocess.preprocess import preprocess
from step4_encoder.model import ImageBranch
from step5_decision.decision import decide, load_thresholds
from step6_output.output import build_result, to_dict


class ImagePipeline:
    def __init__(self, checkpoint_path: str, thresholds: dict, device: str = "cpu"):
        ckpt = torch.load(checkpoint_path, map_location=device)
        if ckpt["num_classes"] != 3:
            raise ValueError("This pipeline runs dump mode (3 trained classes) only.")
        self.model = ImageBranch(num_classes=3, emb_dim=ckpt["emb_dim"], **ckpt["encoder_kwargs"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.thresholds = thresholds
        self.device = device

    @torch.no_grad()
    def run(self, path: str) -> dict:
        img = load_gray(path)                                   # step 1
        quality = quality_flags(img)                            # step 2
        if not quality["usable"]:
            # Never classify a bad image as Healthy. Send it to review instead.
            result = build_result(
                z=[0.0] * self.model.encoder.proj.out_features,
                probs3=[1 / 3, 1 / 3, 1 / 3],
                ood_score=0.0, decision=OTHERS, reason="poor_quality", quality=quality,
            )
            return to_dict(result)

        x = torch.from_numpy(preprocess(img)).unsqueeze(0).to(self.device)  # step 3
        z, logits = self.model(x)                               # step 4
        probs3 = torch.softmax(logits, dim=1)[0].cpu().numpy()
        ood_score = 0.0  # placeholder until the prototype-distance OOD score is added
        decision, reason = decide(probs3, ood_score, self.thresholds)       # step 5
        result = build_result(z[0].cpu().numpy(), probs3, ood_score,
                              decision, reason, quality)                    # step 6
        return to_dict(result)


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="configs/image_config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    thresholds, _ = load_thresholds(cfg["thresholds"])   # tuned thresholds when results/tuned_thresholds.json exists
    pipe = ImagePipeline(args.checkpoint, thresholds)
    print(json.dumps(pipe.run(args.image), indent=2))


if __name__ == "__main__":
    main()
