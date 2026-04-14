from dataclasses import dataclass
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class ChatTemplateTokenization:
    prompt: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    query_slice: slice
    answer_slice: slice


@dataclass
class ChatGenerationInput:
    prompt: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor


def _char_to_token_index(offsets: Sequence[Tuple[int, int]], char_pos: int) -> int:
    """Map a character index in the prompt string to a token index.

    Inputs:
    - offsets: Token offset mapping from tokenizer(..., return_offsets_mapping=True).
    - char_pos: Character position in the prompt string.

    Output:
    - Token index corresponding to char_pos (or insertion position).
    """
    for idx, (start, end) in enumerate(offsets):
        if start <= char_pos < end:
            return idx
        if start >= char_pos:
            return idx
    return len(offsets)


def _char_span_to_token_slice(
    offsets: Sequence[Tuple[int, int]],
    start_char: int,
    end_char: int,
) -> slice:
    """Convert a character span [start_char, end_char) to a token slice.

    Inputs:
    - offsets: Token offset mapping.
    - start_char/end_char: Character span in prompt string.

    Output:
    - Python slice selecting tokens that overlap the character span.
    """
    if end_char <= start_char:
        empty_idx = _char_to_token_index(offsets, start_char)
        return slice(empty_idx, empty_idx)

    token_start = None
    token_end = None
    for idx, (start, end) in enumerate(offsets):
        if end <= start_char:
            continue
        if start >= end_char:
            break
        if token_start is None:
            token_start = idx
        token_end = idx + 1

    if token_start is None:
        empty_idx = _char_to_token_index(offsets, start_char)
        return slice(empty_idx, empty_idx)
    return slice(token_start, token_end)


def build_chat_template_with_slices(
    tokenizer,
    system_prompt: str,
    query: str,
    answer: str = "",
) -> ChatTemplateTokenization:
    """
    Build chat-formatted prompt text and recover token slices for query/answer spans.

    Inputs:
    - tokenizer: Chat tokenizer (expects fast tokenizer with offset mapping support).
    - system_prompt: System role text.
    - query: User role text.
    - answer: Assistant role text (possibly empty).

    Output:
    - ChatTemplateTokenization with prompt, token tensors, and query/answer slices.
    """
    # Helpful marker strings to locate query/answer spans in raw text.
    query_start_marker = "<<Q_START_MARKER_58e4>>"
    query_end_marker = "<<Q_END_MARKER_58e4>>"
    answer_start_marker = "<<A_START_MARKER_58e4>>"
    answer_end_marker = "<<A_END_MARKER_58e4>>"

    # TODO [Part 1.1]
    # Key inputs:
    # - system_prompt/query/answer define the three chat message contents.
    # - marker strings above must wrap query/answer so you can recover spans.
    # Key helper functions:
    # - tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=False)
    # - tokenizer(..., return_offsets_mapping=True)
    # - _char_span_to_token_slice(offsets, start_char, end_char)
    # Functionality to achieve:
    # 1) Build chat text with markers and split it back into pre_query/query/between/answer/post_answer.
    # 2) Compute char spans for query/answer in the final prompt.
    # 3) Convert char spans to token slices and return ChatTemplateTokenization.
    # START TODO
    raise NotImplementedError("TODO [Part 1.1]: implement build_chat_template_with_slices")
    # END TODO


def build_chat_generation_input(
    tokenizer,
    system_prompt: str,
    query: str,
) -> ChatGenerationInput:
    """Build chat-formatted generation context for system+user turns.

    Inputs:
    - system_prompt: System instruction string.
    - query: User query string.

    Output:
    - ChatGenerationInput with prompt text, input_ids, and attention_mask.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    tokenized = tokenizer(
        prompt,
        add_special_tokens=False,
        return_attention_mask=True,
    )
    input_ids = torch.tensor(tokenized["input_ids"], dtype=torch.long)
    attention_mask = torch.tensor(tokenized["attention_mask"], dtype=torch.long)
    return ChatGenerationInput(
        prompt=prompt,
        input_ids=input_ids,
        attention_mask=attention_mask,
    )


def compute_nll_on_slice(
    model,
    input_ids: torch.Tensor,
    token_slice: slice,
    attention_mask: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Compute autoregressive NLL over a target token slice.

    Inputs:
    - model: Causal LM returning logits.
    - input_ids: 1D tokenized prompt.
    - token_slice: Slice of tokens to evaluate.
    - attention_mask: Optional mask aligned with input_ids.
    - reduction: One of {"none", "sum", "mean"}.

    Output:
    - Loss tensor (scalar for "sum"/"mean", per-token for "none").
    """
    if input_ids.ndim != 1:
        raise ValueError("input_ids must be a 1D tensor.")

    start = 0 if token_slice.start is None else token_slice.start
    stop = input_ids.shape[0] if token_slice.stop is None else token_slice.stop

    if stop <= start:
        return torch.tensor(0.0, device=input_ids.device)
    if start < 1:
        raise ValueError("Slice must start at >= 1 because token 0 has no previous-token predictor.")

    # TODO [Part 1.2]
    # Key inputs:
    # - start/stop are already derived from token_slice.
    # - input_ids and optional attention_mask are 1D prompt tensors.
    # Key helper functions:
    # - model(...).logits
    # - F.cross_entropy(..., reduction="none")
    # Key functionality:
    # 1) Use logits[start-1:stop-1] to predict targets input_ids[start:stop].
    # 2) Compute token losses with reduction="none".
    # 3) Apply requested reduction and return.
    # TODO [Part 1.2]
    # START TODO
    raise NotImplementedError("TODO [Part 1.2]: implement compute_nll_on_slice")
    # END TODO


@torch.no_grad()
def autoregressive_generate(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    attention_mask: torch.Tensor | None = None,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
):
    """
    Generate continuation tokens and decode only newly generated text.

    Inputs:
    - model/tokenizer: Causal LM and tokenizer.
    - input_ids: 1D prompt token IDs.
    - max_new_tokens: Generation cap.
    - attention_mask: Optional prompt mask.
    - do_sample/temperature/top_p: Decoding controls.

    Output:
    - (full_sequence_ids, generated_new_ids, generated_text).
    """
    if input_ids.ndim != 1:
        raise ValueError("input_ids must be a 1D tensor.")

    # TODO [Part 1.3]
    # Key inputs:
    # - input_ids (and optional attention_mask) define the generation prefix.
    # - max_new_tokens/do_sample/temperature/top_p control decoding.
    # Key helper functions:
    # - model.generate(...)
    # - tokenizer.decode(..., skip_special_tokens=True)
    # Key functionality:
    # 1) Run generation on a batch dimension of size 1.
    # 2) Slice out only newly generated token IDs.
    # 3) Decode new tokens and return full ids, new ids, decoded text.
    # TODO [Part 1.3]
    # START TODO
    raise NotImplementedError("TODO [Part 1.3]: implement autoregressive_generate")
    # END TODO
