"""Bio_ClinicalBERT teacher, used only during training. `transformers` is imported lazily."""

import torch
from torch import nn

from ...constants import NUM_CLASSES
from ..common import masked_mean


class ClinicalBertTeacher(nn.Module):
    def __init__(self, model_name: str, num_classes: int = NUM_CLASSES, max_length: int = 96,
                 local_files_only: bool = False, dropout: float = 0.1) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError("the text teacher needs the `transformers` package (see requirements.txt)") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.backbone = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        self.max_length = max_length
        self.hidden_size = self.backbone.config.hidden_size
        self.num_layers = self.backbone.config.num_hidden_layers
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.hidden_size, num_classes))

    @property
    def device(self) -> torch.device:
        # After INT8 dynamic quantization (the PTQ baseline) linear layers no longer hold parameters.
        param = next(self.parameters(), None)
        return param.device if param is not None else torch.device("cpu")

    def forward(self, texts: list[str], return_hidden: bool = False):
        """Returns logits, and with `return_hidden` also mean-pooled states (index 0 = embeddings)."""
        encoded = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length,
                                 return_tensors="pt").to(self.device)
        output = self.backbone(**encoded, output_hidden_states=return_hidden)
        mask = encoded["attention_mask"].bool()
        logits = self.classifier(masked_mean(output.last_hidden_state, mask))
        if not return_hidden:
            return logits
        return logits, [masked_mean(h, mask) for h in output.hidden_states]
