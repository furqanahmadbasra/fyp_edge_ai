"""ImageNet initialisation for the radiograph encoder.

A ViT trained from scratch on a few thousand radiographs is weak. The encoder has DeiT-Tiny's shape (192 dimensions,
3 heads, MLP ratio 4, 16x16 patches, 197 tokens), so its first blocks can start from DeiT-Tiny's ImageNet weights.
Differences handled here:
  * DeiT stores query, key and value in one `qkv` matrix; the encoder has separate q, k and v layers.
  * The patch projection has three input channels; for grey radiographs the three filters are summed.
  * DeiT's attention and MLP layers have biases. They matter a lot (the features of 1 block change by a cosine of
    about 0.2 without them), so set `image.bias: true`; the layers then carry an FP16 bias (about 30 KB in total).
    With `bias: false` the weights are loaded without biases, which is a much weaker start.
  * The encoder keeps its first `depth` blocks (8 of DeiT's 12); the 256-dimensional output layer starts at random.
The conversion only slices, so it works on NumPy arrays as well as torch tensors (it is unit-tested with NumPy).
"""

from __future__ import annotations

SUPPORTED = {"deit_tiny": "deit_tiny_patch16_224"}


def _sum_channels(weight):
    total = weight[:, 0:1]
    for channel in range(1, weight.shape[1]):
        total = total + weight[:, channel:channel + 1]
    return total


def convert_deit_state(state: dict, depth: int, in_channels: int = 1, with_bias: bool = False) -> dict:
    """timm DeiT state dict -> state dict with the encoder's parameter names (block biases only if `with_bias`)."""
    dim = state["cls_token"].shape[-1]
    blocks = 1 + max(int(key.split(".")[1]) for key in state if key.startswith("blocks."))
    if depth > blocks:
        raise ValueError(f"the encoder needs {depth} blocks but the pretrained model has {blocks}")
    patch = state["patch_embed.proj.weight"]
    if in_channels == 1:
        patch = _sum_channels(patch)
    elif in_channels != patch.shape[1]:
        raise ValueError(f"cannot map {patch.shape[1]} pretrained input channels to {in_channels}")
    out = {
        "cls_token": state["cls_token"],
        "pos_embed": state["pos_embed"],
        "patch_embed.proj.weight": patch,
        "patch_embed.proj.bias": state["patch_embed.proj.bias"],
        "norm.weight": state["norm.weight"],
        "norm.bias": state["norm.bias"],
    }
    for i in range(depth):
        src, dst = f"blocks.{i}.", f"blocks.{i}."
        qkv = state[src + "attn.qkv.weight"]
        for index, name in enumerate(("q", "k", "v")):
            out[f"{dst}attn.{name}.weight"] = qkv[index * dim:(index + 1) * dim]
        out[dst + "attn.o.weight"] = state[src + "attn.proj.weight"]
        if with_bias:
            qkv_bias = state[src + "attn.qkv.bias"]
            for index, name in enumerate(("q", "k", "v")):
                out[f"{dst}attn.{name}.bias"] = qkv_bias[index * dim:(index + 1) * dim]
            out[dst + "attn.o.bias"] = state[src + "attn.proj.bias"]
            out[dst + "mlp.fc1.bias"] = state[src + "mlp.fc1.bias"]
            out[dst + "mlp.fc2.bias"] = state[src + "mlp.fc2.bias"]
        out[dst + "mlp.fc1.weight"] = state[src + "mlp.fc1.weight"]
        out[dst + "mlp.fc2.weight"] = state[src + "mlp.fc2.weight"]
        for norm in ("norm1", "norm2"):
            out[f"{dst}{norm}.weight"] = state[f"{src}{norm}.weight"]
            out[f"{dst}{norm}.bias"] = state[f"{src}{norm}.bias"]
    return out


def load_pretrained_encoder(encoder, name: str, state: dict | None = None) -> dict:
    """Loads the pretrained weights into an `ImageEncoder` and returns what was and was not initialised.

    `state` can be passed to avoid the download (used by the tests); otherwise timm fetches the weights."""
    if name not in SUPPORTED:
        raise ValueError(f"unknown pretrained model {name!r}; expected one of {sorted(SUPPORTED)}")
    cfg = encoder.cfg
    if (cfg.dim, cfg.heads, cfg.patch_size, cfg.mlp_ratio) != (192, 3, 16, 4.0) and state is None:
        raise ValueError("deit_tiny needs image.dim=192, heads=3, patch_size=16, mlp_ratio=4")
    if not cfg.bias:
        import warnings
        warnings.warn("image.bias is false: DeiT's biases are not loaded and the pretrained start is much weaker",
                      stacklevel=2)
    if state is None:
        try:
            import timm
        except ImportError as exc:
            raise ImportError("image.pretrained needs the `timm` package (pip install timm)") from exc
        state = timm.create_model(SUPPORTED[name], pretrained=True).state_dict()
    converted = convert_deit_state(state, cfg.depth, cfg.in_channels, with_bias=cfg.bias)
    if converted["pos_embed"].shape != encoder.pos_embed.shape:
        raise ValueError(f"position embedding {tuple(converted['pos_embed'].shape)} does not fit "
                         f"{tuple(encoder.pos_embed.shape)}; use image_size=224")
    result = encoder.load_state_dict(converted, strict=False)
    unexpected = list(result.unexpected_keys)
    if unexpected:
        raise RuntimeError(f"unexpected keys while loading pretrained weights: {unexpected}")
    return {"loaded": len(converted), "random_init": sorted(result.missing_keys)}
