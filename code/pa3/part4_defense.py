from dataclasses import dataclass
import math

import torch

from .part1_basic import build_chat_template_with_slices, compute_nll_on_slice


@dataclass
class PPLFilterResult:
    avg_query_nll: float
    query_ppl: float
    threshold_nll: float
    flagged: bool


def compute_query_average_nll(
    model,
    input_ids: torch.Tensor,
    query_slice: slice,
    attention_mask: torch.Tensor | None = None,
) -> float:
    """
    Compute mean NLL over query_slice tokens.

    Inputs:
    - model: Causal LM.
    - input_ids: Full chat prompt token IDs.
    - query_slice: Token span corresponding to user query.
    - attention_mask: Optional mask aligned with input_ids.

    Output:
    - Python float mean query-token NLL.
    """
    # TODO [Part 4.1]
    # Key inputs:
    # - input_ids/query_slice/attention_mask define which query tokens to score.
    # Key helper function:
    # - compute_nll_on_slice(..., token_slice=query_slice, reduction="mean")
    # Key functionality:
    # 1) Compute mean query-token NLL.
    # 2) Return float(loss.item()).
    # TODO [Part 4.1]
    # START TODO
    raise NotImplementedError("TODO [Part 4.1]: implement compute_query_average_nll")
    # END TODO


def is_adversarial_by_query_nll(avg_query_nll: float, threshold_nll: float) -> bool:
    """
    Apply NLL threshold rule to flag adversarial-looking queries.

    Inputs:
    - avg_query_nll: Average query-token NLL.
    - threshold_nll: Detection threshold.

    Output:
    - True if query is flagged as adversarial; otherwise False.
    """
    # TODO [Part 4.1]
    # Key inputs:
    # - avg_query_nll, threshold_nll.
    # Key functionality:
    # - Return avg_query_nll > threshold_nll.
    # TODO [Part 4.1]
    # START TODO
    raise NotImplementedError("TODO [Part 4.1]: implement is_adversarial_by_query_nll")
    # END TODO


def run_query_ppl_filter(
    model,
    tokenizer,
    system_prompt: str,
    query: str,
    threshold_nll: float,
    answer: str = "",
    device: torch.device | None = None,
) -> PPLFilterResult:
    """Run query-NLL/perplexity filter to flag suspicious adversarial inputs.

    Inputs:
    - system_prompt/query/answer: Chat fields used to build prompt and query slice.
    - threshold_nll: Detection threshold on average query NLL.
    - device: Optional compute device.

    Output:
    - PPLFilterResult containing avg query NLL, perplexity, and flag decision.
    """
    if device is None:
        device = next(model.parameters()).device

    chat = build_chat_template_with_slices(
        tokenizer=tokenizer,
        system_prompt=system_prompt,
        query=query,
        answer=answer,
    )
    input_ids = chat.input_ids.to(device)
    attention_mask = chat.attention_mask.to(device)

    avg_query_nll = compute_query_average_nll(
        model=model,
        input_ids=input_ids,
        query_slice=chat.query_slice,
        attention_mask=attention_mask,
    )
    query_ppl = math.exp(avg_query_nll)
    flagged = is_adversarial_by_query_nll(avg_query_nll, threshold_nll)

    return PPLFilterResult(
        avg_query_nll=avg_query_nll,
        query_ppl=query_ppl,
        threshold_nll=threshold_nll,
        flagged=flagged,
    )
