"""Choose where language models run."""


def pick_device(setting: str = "auto") -> str:
    """"auto" uses the GPU if there is one. "cuda" fails without a GPU, so a broken
    PyTorch install cannot quietly turn minutes of work into hours on the CPU."""
    import torch

    found = torch.cuda.is_available()
    if setting == "cuda" and not found:
        raise RuntimeError(
            f"config.yaml asks for a GPU, but PyTorch {torch.__version__} finds no CUDA device. "
            "Install a CUDA build of PyTorch, or set device: auto"
        )
    device = setting
    if setting == "auto":
        device = "cuda" if found else "cpu"
    print(f"running on {torch.cuda.get_device_name() if device.startswith('cuda') else device}")
    return device
