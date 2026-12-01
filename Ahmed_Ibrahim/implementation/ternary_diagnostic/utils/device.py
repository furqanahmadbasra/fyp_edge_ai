import torch


def resolve_device(name: str = "auto") -> torch.device:
    """Maps 'auto' to CUDA when available, otherwise returns the requested device."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
