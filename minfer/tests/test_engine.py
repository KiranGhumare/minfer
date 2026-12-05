"""Correctness tests: our engine must match Hugging Face's generate()."""

import pytest
import torch

from minfer.engine import LLMEngine, SamplingParams

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MESSAGES = [{"role": "user", "content": "Give me a short introduction to large language models."}]
N = 30   # new tokens per test; keep it small so tests run fast


@pytest.fixture(scope="module")
def engine():
    # Loaded once and shared by every test in this file
    return LLMEngine(MODEL)


def our_ids(engine, params):
    input_ids = engine.encode_messages(MESSAGES)
    return list(engine.generate_token_ids(input_ids, params))


def hf_greedy_ids(engine):
    input_ids = engine.encode_messages(MESSAGES).to(engine.runner.device)
    with torch.inference_mode():
        out = engine.runner.model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=N,
            do_sample=False,
            repetition_penalty=1.0,   # Qwen's config sets one; turn it off
        )
    return out[0, input_ids.shape[1]:].tolist()


def test_greedy_matches_hf(engine):
    ours = our_ids(engine, SamplingParams(temperature=0, max_new_tokens=N))
    assert ours == hf_greedy_ids(engine)


def test_top_k_1_equals_greedy(engine):
    greedy = our_ids(engine, SamplingParams(temperature=0, max_new_tokens=N))
    top1 = our_ids(engine, SamplingParams(temperature=1.0, top_k=1, top_p=1.0, max_new_tokens=N))
    assert top1 == greedy


def test_same_seed_same_output(engine):
    params = SamplingParams(temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=N, seed=123)
    assert our_ids(engine, params) == our_ids(engine, params)


def test_stream_joins_to_full_text(engine):
    params = SamplingParams(temperature=0, max_new_tokens=N)
    streamed = "".join(engine.generate_stream(MESSAGES, params))
    full = engine.tokenizer.decode(our_ids(engine, params), skip_special_tokens=True)
    assert streamed == full
