"""Sampling: turn the model's scores (logits) into one chosen token."""

from dataclasses import dataclass

import torch


@dataclass
class SamplingParams:
    """Settings for one generation request."""

    temperature: float = 0.7    # 0 = greedy (no randomness)
    top_k: int = 20             # 0 = off
    top_p: float = 0.8          # 1.0 = off
    max_new_tokens: int = 256
    seed: int | None = None     # set it to make sampling repeatable


def sample(logits: torch.Tensor, temperature: float = 1.0,
           top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """Pick one token ID from a 1-D logits tensor of shape [vocab_size].

    Returns a 0-d tensor holding the token ID.
    """
    # temperature 0 means greedy: always take the highest score
    if temperature == 0:
        return torch.argmax(logits)

    # 1. Temperature: <1 makes the model more confident, >1 more random.
    #    Work in float32 so tiny probabilities don't underflow in float16.
    logits = logits.float() / temperature

    # 2. Top-k: keep only the k highest scores
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        kth_best = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))

    # 3. Top-p: keep the smallest set of tokens whose probabilities add up to p
    if top_p < 1.0:
        sorted_logits, sorted_ids = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        # remove a token if the tokens BEFORE it already reach p
        # (this always keeps the top token)
        remove = (cumulative - probs) > top_p
        sorted_logits[remove] = float("-inf")
        # put the scores back in the original vocab order
        logits = torch.full_like(logits, float("-inf")).scatter(0, sorted_ids, sorted_logits)

    # 4. Scores -> probabilities, then draw one token at random
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)[0]
