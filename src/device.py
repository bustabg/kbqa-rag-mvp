import torch

def get_device() -> str:
    """Pick the torch device.

    For this MVP I assume a CUDA machine (embedding/indexing is much faster).
    If you want a slower CPU fallback, return "cpu" instead of raising here.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Install a CUDA-enabled PyTorch build and ensure "
            "the NVIDIA driver is visible (nvidia-smi)."
        )
    return "cuda"
