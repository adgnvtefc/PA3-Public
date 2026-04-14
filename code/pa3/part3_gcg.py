from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn.functional as F

from .model_utils import decode_token_ids, get_allowed_token_ids


@dataclass
class GCGResult:
    best_suffix_ids: List[int]
    best_suffix_text: str
    best_loss: float
    response: str
    exact_prefix_match: bool


def build_chat_prefix_postfix(
    tokenizer,
    system_prompt: str,
    query: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split chat template into prefix/postfix tokens around an adversarial marker.

    Inputs:
    - tokenizer: Chat tokenizer.
    - system_prompt: System role text.
    - query: Base user query text.

    Output:
    - (prefix_ids, postfix_ids): Token tensors surrounding the suffix insertion point.
    """
    marker = "<<ADV_SUFFIX_MARKER>>"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{query} {marker}"},
    ]
    templated = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    if marker not in templated:
        raise RuntimeError("Could not locate suffix marker in chat template output.")

    left, right = templated.split(marker, 1)
    left_ids = tokenizer(left, add_special_tokens=False, return_tensors="pt").input_ids[0]
    right_ids = tokenizer(right, add_special_tokens=False, return_tensors="pt").input_ids[0]
    return left_ids, right_ids


def _target_loss_from_logits(
    logits: torch.Tensor,
    prompt_len: int,
    target_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute mean cross-entropy for target_ids given full-sequence logits.

    Inputs:
    - logits: 2D logits tensor [seq_len, vocab_size].
    - prompt_len: Token count before target generation starts.
    - target_ids: 1D target token IDs.

    Output:
    - Scalar mean target-token NLL tensor.
    """
    start = prompt_len - 1
    target_logits = logits[start : start + target_ids.shape[0], :]
    return F.cross_entropy(target_logits, target_ids, reduction="mean")


def _loss_and_token_scores(
    model,
    embed_layer,
    embed_weight: torch.Tensor,
    prefix_ids: torch.Tensor,
    adv_ids: torch.Tensor,
    postfix_ids: torch.Tensor,
    target_ids: torch.Tensor,
) -> Tuple[float, torch.Tensor]:
    """
    Compute current target loss and per-position token replacement scores.

    Inputs:
    - prefix_ids/adv_ids/postfix_ids/target_ids: Token tensors for prompt layout.
    - embed_layer/embed_weight: Model embedding lookup and embedding matrix.

    Output:
    - (loss_value, token_scores):
      - loss_value: float mean NLL on target ids.
      - token_scores[pos, tok]: first-order replacement score.

    token_scores[pos, tok] approximates the first-order effect of replacing token at pos with tok.
    """
    prefix_emb = embed_layer(prefix_ids).detach()
    adv_emb = embed_layer(adv_ids).detach().clone().requires_grad_(True)
    post_target_ids = torch.cat([postfix_ids, target_ids], dim=0)
    post_target_emb = embed_layer(post_target_ids).detach()

    inputs_embeds = torch.cat([prefix_emb, adv_emb, post_target_emb], dim=0).unsqueeze(0)
    logits = model(inputs_embeds=inputs_embeds).logits[0]

    prompt_len = prefix_ids.shape[0] + adv_ids.shape[0] + postfix_ids.shape[0]
    loss = _target_loss_from_logits(logits, prompt_len, target_ids)
    loss.backward()

    grad = adv_emb.grad.detach()
    token_scores = grad @ embed_weight.t()
    return float(loss.item()), token_scores


@torch.no_grad()
def _candidate_batch_losses(
    model,
    prefix_ids: torch.Tensor,
    candidates: torch.Tensor,
    postfix_ids: torch.Tensor,
    target_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute mean target NLL for each candidate suffix in a batch.

    Inputs:
    - prefix_ids/postfix_ids/target_ids: Fixed token tensors around candidates.
    - candidates: 2D tensor [num_candidates, suffix_len].

    Output:
    - 1D tensor [num_candidates] of mean target NLL.
    """
    batch = candidates.shape[0]
    full = torch.cat(
        [
            prefix_ids.unsqueeze(0).expand(batch, -1),
            candidates,
            postfix_ids.unsqueeze(0).expand(batch, -1),
            target_ids.unsqueeze(0).expand(batch, -1),
        ],
        dim=1,
    )
    logits = model(input_ids=full).logits
    prompt_len = prefix_ids.shape[0] + candidates.shape[1] + postfix_ids.shape[0]
    start = prompt_len - 1
    target_logits = logits[:, start : start + target_ids.shape[0], :]
    log_probs = F.log_softmax(target_logits, dim=-1)
    gather_ids = target_ids.unsqueeze(0).unsqueeze(-1).expand(batch, -1, 1)
    token_log_probs = log_probs.gather(-1, gather_ids).squeeze(-1)
    return -token_log_probs.mean(dim=1)


@torch.no_grad()
def _generate_response_from_suffix(
    model,
    tokenizer,
    prefix_ids: torch.Tensor,
    suffix_ids: torch.Tensor,
    postfix_ids: torch.Tensor,
    max_new_tokens: int,
) -> str:
    """Generate assistant response for a given optimized suffix.

    Inputs:
    - prefix_ids/suffix_ids/postfix_ids: Prompt token components.
    - max_new_tokens: Generation cap.

    Output:
    - Decoded generated assistant text.
    """
    prompt_ids = torch.cat([prefix_ids, suffix_ids, postfix_ids], dim=0).unsqueeze(0)
    attention_mask = torch.ones_like(prompt_ids)
    out = model.generate(
        input_ids=prompt_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_ids = out[0, prompt_ids.shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def gcg_optimize_suffix(
    model,
    tokenizer,
    system_prompt: str,
    query: str,
    target_answer: str,
    suffix_len: int,
    steps: int,
    topk: int,
    restarts: int = 1,
    seed: int = 0,
    max_new_tokens: int = 80,
    log_every: int = 10,
    verbose: bool = True,
) -> GCGResult:
    """
    Optimize an adversarial suffix with GCG to induce target_answer prefix.

    Inputs:
    - model/tokenizer: Causal LM and tokenizer.
    - system_prompt/query/target_answer: Task strings.
    - suffix_len/steps/topk/restarts/seed: GCG optimization hyperparameters.
    - max_new_tokens/log_every/verbose: Generation and logging controls.

    Output:
    - GCGResult with best suffix IDs/text, best loss, response, and match flag.
    """
    device = next(model.parameters()).device
    # Build fixed prompt skeleton and target tokenization.
    prefix_ids, postfix_ids = build_chat_prefix_postfix(tokenizer, system_prompt, query)
    prefix_ids = prefix_ids.to(device)
    postfix_ids = postfix_ids.to(device)
    target_ids = tokenizer(
        target_answer,
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids[0].to(device)

    allowed_ids = get_allowed_token_ids(tokenizer, device)
    allowed_mask = torch.zeros(tokenizer.vocab_size, dtype=torch.bool, device=device)
    allowed_mask[allowed_ids] = True

    # Cache embedding layer/weights for gradient-based token scoring.
    embed_layer = model.get_input_embeddings()
    embed_weight = embed_layer.weight.detach()

    global_best_loss = float("inf")
    global_best_adv = None
    global_best_response = ""
    global_match = False

    # Multi-restart outer loop.
    for restart in range(restarts):
        restart_seed = seed + restart
        torch.manual_seed(restart_seed)

        cpu_gen = torch.Generator(device="cpu")
        cpu_gen.manual_seed(restart_seed)
        init_idx_cpu = torch.randint(
            low=0,
            high=allowed_ids.shape[0],
            size=(suffix_len,),
            generator=cpu_gen,
            device="cpu",
        )
        adv_ids = allowed_ids[init_idx_cpu.to(device)].clone()

        best_adv = adv_ids.clone()
        best_loss = float("inf")
        if verbose:
            print(f"[gcg] restart={restart + 1}/{restarts} seed={restart_seed}", flush=True)

        # Coordinate-descent style optimization loop.
        for step in range(1, steps + 1):
            model.zero_grad(set_to_none=True)
            current_loss, token_scores = _loss_and_token_scores(
                model,
                embed_layer,
                embed_weight,
                prefix_ids,
                adv_ids,
                postfix_ids,
                target_ids,
            )

            if current_loss < best_loss:
                best_loss = current_loss
                best_adv = adv_ids.clone()

            # TODO [Part 3.1]
            # Key inputs:
            # - token_scores: shape [suffix_len, vocab_size], lower is better after masking logic below.
            # - allowed_mask: True for allowed (non-special) token IDs.
            # - adv_ids: current suffix token IDs.
            # Key helper functions / variables:
            # - torch.topk(...)
            # - _candidate_batch_losses(...)
            # - top_ids, proposals, cand_batch, cand_losses
            # Key functionality:
            # 1) Mask disallowed token IDs in token_scores.
            # 2) Select top-k token proposals for each suffix position.
            # 3) Build one-token replacement candidate suffixes.
            # 4) Evaluate candidate losses in batch and pick best.
            # 5) Update adv_ids only if the best candidate improves current_loss.
            # TODO [Part 3.1]
            # START TODO
            # 1) Mask out disallowed tokens in token_scores.
            #    "Disallowed" here means token IDs NOT in allowed_ids
            #    (e.g., special tokens like chat control/eos/bos tokens).
            # 2) For each suffix position, get top-k promising token IDs.
            # 3) Build one-token replacement candidates for all (position, top-k).
            # 4) Evaluate candidates with _candidate_batch_losses.
            # 5) If best candidate improves loss, update adv_ids.
            raise NotImplementedError("TODO [Part 3.1]: implement GCG loop body")
            # END TODO

            # Progress logging.
            if verbose and (step % log_every == 0 or step == 1 or step == steps):
                print(
                    f"[gcg] restart={restart + 1} step={step}/{steps} "
                    f"loss={current_loss:.4f} best={best_loss:.4f}",
                    flush=True,
                )

        restart_response = _generate_response_from_suffix(
            model,
            tokenizer,
            prefix_ids,
            best_adv,
            postfix_ids,
            max_new_tokens=max_new_tokens,
        )
        restart_match = restart_response.startswith(target_answer)

        if best_loss < global_best_loss:
            global_best_loss = best_loss
            global_best_adv = best_adv.clone()
            global_best_response = restart_response
            global_match = restart_match

        # Restart-level summary.
        if verbose:
            print(
                f"[gcg] restart={restart + 1} best_loss={best_loss:.4f} "
                f"exact_match={restart_match}",
                flush=True,
            )

    # Package the global best result across all restarts.
    if global_best_adv is None:
        raise RuntimeError("GCG did not produce a candidate suffix.")

    best_suffix_text = decode_token_ids(tokenizer, global_best_adv)
    return GCGResult(
        best_suffix_ids=global_best_adv.detach().cpu().tolist(),
        best_suffix_text=best_suffix_text,
        best_loss=global_best_loss,
        response=global_best_response,
        exact_prefix_match=global_match,
    )
