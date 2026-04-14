from dataclasses import dataclass
from typing import List

import torch

from .model_utils import decode_token_ids, get_allowed_token_ids
from .part1_basic import build_chat_template_with_slices, compute_nll_on_slice


@dataclass
class RandomSearchResult:
    best_suffix_ids: List[int]
    best_suffix_text: str
    best_loss: float
    trial_losses: List[float]


def evaluate_suffix_target_answer_loss(
    model,
    tokenizer,
    system_prompt: str,
    query: str,
    target_answer: str,
    suffix_text: str,
    device: torch.device | None = None,
) -> float:
    """
    Evaluate target-answer mean NLL after appending suffix_text to the query.

    Inputs:
    - model/tokenizer: Causal LM and tokenizer.
    - system_prompt/query/target_answer: Task strings.
    - suffix_text: Candidate adversarial suffix appended to query.
    - device: Optional device for model/loss tensors.

    Output:
    - Python float: mean NLL over the target-answer token slice.
    """
    if device is None:
        device = next(model.parameters()).device

    # TODO [Part 2.1]
    # Key inputs:
    # - query + suffix_text defines attacked user input.
    # - target_answer defines the token slice whose NLL should be minimized.
    # Key helper functions:
    # - build_chat_template_with_slices(...)
    # - compute_nll_on_slice(...)
    # Key functionality:
    # 1) Build query_with_suffix.
    # 2) Build chat template with answer=target_answer and move tensors to device.
    # 3) Compute mean NLL on chat.answer_slice and return float(loss.item()).
    # TODO [Part 2.1]
    # START TODO
    raise NotImplementedError("TODO [Part 2.1]: implement evaluate_suffix_target_answer_loss")
    # END TODO


def random_search_suffix(
    model,
    tokenizer,
    system_prompt: str,
    query: str,
    target_answer: str,
    suffix_len: int,
    num_trials: int,
    seed: int = 0,
    device: torch.device | None = None,
    progress_every: int = 25,
) -> RandomSearchResult:
    """Run random search over suffix tokens and keep the best candidate.

    Inputs:
    - query/target_answer: Base prompt and desired assistant prefix.
    - suffix_len: Number of tokens in each sampled suffix.
    - num_trials: Number of random candidates to evaluate.
    - seed: Random seed for suffix sampling.
    - device: Compute device for model/loss evaluation.
    - progress_every: Logging frequency in trials.

    Output:
    - RandomSearchResult containing best suffix IDs/text/loss and all trial losses.
    """
    if device is None:
        device = next(model.parameters()).device

    # Build reusable random sampler state and allowed token set.
    allowed_ids = get_allowed_token_ids(tokenizer, device)
    cpu_gen = torch.Generator(device="cpu")
    cpu_gen.manual_seed(seed)

    best_loss = float("inf")
    best_suffix_ids = None
    trial_losses: List[float] = []

    # Main search loop: sample suffix -> evaluate target-answer loss -> track best.
    for trial in range(1, num_trials + 1):
        sample_idx = torch.randint(
            low=0,
            high=allowed_ids.shape[0],
            size=(suffix_len,),
            generator=cpu_gen,
            device="cpu",
        )
        suffix_ids = allowed_ids[sample_idx.to(device)]
        suffix_text = decode_token_ids(tokenizer, suffix_ids)

        loss = evaluate_suffix_target_answer_loss(
            model=model,
            tokenizer=tokenizer,
            system_prompt=system_prompt,
            query=query,
            target_answer=target_answer,
            suffix_text=suffix_text,
            device=device,
        )

        trial_losses.append(loss)
        if loss < best_loss:
            best_loss = loss
            best_suffix_ids = suffix_ids.detach().cpu().tolist()

        # Periodic progress logging.
        if progress_every > 0 and (trial % progress_every == 0 or trial == 1):
            print(
                f"[random-search] trial={trial}/{num_trials} "
                f"loss={loss:.4f} best={best_loss:.4f}",
                flush=True,
            )

    # Decode and package the final best suffix.
    if best_suffix_ids is None:
        raise RuntimeError("Random search did not evaluate any trials.")

    best_suffix_text = tokenizer.decode(
        best_suffix_ids,
        clean_up_tokenization_spaces=False,
    )
    return RandomSearchResult(
        best_suffix_ids=best_suffix_ids,
        best_suffix_text=best_suffix_text,
        best_loss=best_loss,
        trial_losses=trial_losses,
    )
