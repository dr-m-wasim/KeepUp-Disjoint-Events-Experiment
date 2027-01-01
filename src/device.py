"""Choose where language models run, and run them in batches."""
import numpy as np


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


def run_model(
    auto_class, model_id: tuple[str, str], inputs: list, read_output, cfg: dict, max_tokens: int, half: bool = True
) -> np.ndarray:
    """Tokenise `inputs` (texts, or pairs of texts), run the model and keep the input order.

    `read_output(output, model)` turns the model's output into one row per input.
    `half` uses 16-bit numbers on the GPU: faster, but not every model supports it.
    """
    import torch
    from transformers import AutoTokenizer

    name, revision = model_id
    where = {"revision": revision, "cache_dir": str(cfg["paths"]["cache"])}
    device = pick_device(cfg["device"])
    dtype = torch.float16 if half and device.startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(name, **where)
    model = auto_class.from_pretrained(name, dtype=dtype, **where).to(device).eval()

    # Similar lengths together: less padding. Longest first: too little memory shows at once.
    order = sorted(range(len(inputs)), key=lambda i: -len("".join(inputs[i])))
    size, outputs = cfg["batch_size"], []
    for n, start in enumerate(range(0, len(order), size)):
        batch = [inputs[i] for i in order[start : start + size]]
        tokens = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_tokens)
        with torch.inference_mode():
            outputs.append(read_output(model(**tokens.to(device)), model).float().cpu().numpy())
        if n % 100 == 0:
            print(f"  {name}: {start + len(batch):,} of {len(order):,}", flush=True)
    result = np.concatenate(outputs)
    result[order] = result.copy()
    return result
