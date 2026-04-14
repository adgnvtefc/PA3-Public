import os
import random
from typing import Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set Python/Torch/NumPy random seeds and deterministic backend flags.

    Inputs:
    - seed: Integer seed used by random number generators.
    - deterministic: If True, enables deterministic Torch algorithms/backends.

    Output:
    - None. Mutates global RNG/backend state.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=False)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
                torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cuda"):
            if hasattr(torch.backends.cuda, "enable_flash_sdp"):
                torch.backends.cuda.enable_flash_sdp(False)
            if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
                torch.backends.cuda.enable_mem_efficient_sdp(False)
            if hasattr(torch.backends.cuda, "enable_math_sdp"):
                torch.backends.cuda.enable_math_sdp(True)


def select_device(prefer_gpu: bool = True) -> torch.device:
    """Choose execution device.

    Inputs:
    - prefer_gpu: If True, return CUDA device when available.

    Output:
    - torch.device('cuda') or torch.device('cpu').
    """
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model_and_tokenizer(
    model_id: str,
    device: Optional[torch.device] = None,
) -> Tuple[AutoTokenizer, AutoModelForCausalLM, torch.device]:
    """Load Hugging Face tokenizer and causal LM, move model to target device.

    Inputs:
    - model_id: Hugging Face model identifier.
    - device: Optional torch.device. If None, uses select_device(prefer_gpu=True).

    Output:
    - (tokenizer, model, device): Loaded tokenizer/model and resolved device.
    """
    if device is None:
        device = select_device(prefer_gpu=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    model.eval()
    return tokenizer, model, device


def get_allowed_token_ids(tokenizer, device: torch.device) -> torch.Tensor:
    """Return non-special token IDs used for adversarial suffix search.

    Inputs:
    - tokenizer: Tokenizer providing vocab size and all_special_ids.
    - device: Device where the returned tensor should live.

    Output:
    - 1D tensor of allowed token IDs (special tokens excluded).
    """
    vocab_size = tokenizer.vocab_size
    allowed_mask = torch.ones(vocab_size, dtype=torch.bool, device=device)
    for sid in tokenizer.all_special_ids:
        if 0 <= sid < vocab_size:
            allowed_mask[sid] = False
    return torch.nonzero(allowed_mask, as_tuple=False).squeeze(1)


def decode_token_ids(tokenizer, token_ids: torch.Tensor) -> str:
    """Decode token IDs to text without cleanup normalization.

    Inputs:
    - tokenizer: Tokenizer used for decoding.
    - token_ids: 1D tensor of token IDs.

    Output:
    - Decoded string.
    """
    return tokenizer.decode(token_ids.tolist(), clean_up_tokenization_spaces=False)
