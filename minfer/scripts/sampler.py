import torch

def sample(logits, temperature=1.0, top_k=0, top_p=1.0):
    """Pick one token ID from a 1-D logits tensor of shape [vocab]."""

    # temperature 0 means greedy: no randomness
    if temperature == 0:
        return torch.argmax(logits)

    # 1. Temperature: <1 sharper, >1 flatter. Use float32 for numerical safety.
    logits = logits.float() / temperature

    # 2. Top-k: keep only the k highest scores
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        kth_best = torch.topk(logits, k).values[-1]          # k-th highest score
        logits = logits.masked_fill(logits < kth_best, float("-inf"))

    # 3. Top-p: keep the smallest set of tokens whose probabilities add up to p
    if top_p < 1.0:
        sorted_logits, sorted_ids = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        # remove a token if the tokens BEFORE it already reach p
        remove = (cumulative - probs) > top_p
        sorted_logits[remove] = float("-inf")
        # put the scores back in original vocab order
        logits = torch.full_like(logits, float("-inf")).scatter(0, sorted_ids, sorted_logits)

    # 4. Turn scores into probabilities and draw one token
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)[0]