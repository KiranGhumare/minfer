"""LLMEngine: chat messages in, text out (all at once or streamed)."""

from collections.abc import Iterator

import torch

from .model_runner import ModelRunner
from .sampler import SamplingParams, sample


class LLMEngine:
    def __init__(self, model_name: str, device: str | None = None,
                 dtype: torch.dtype | None = None):
        self.runner = ModelRunner(model_name, device, dtype)
        self.tokenizer = self.runner.tokenizer

    def encode_messages(self, messages: list[dict]) -> torch.Tensor:
        """Chat messages -> prompt token IDs, shape [1, prompt_len]."""
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer(text, return_tensors="pt").input_ids

    def generate_token_ids(self, input_ids: torch.Tensor,
                           params: SamplingParams) -> Iterator[int]:
        """The core loop: prefill once, then decode one token at a time.

        Yields each new token ID (including the final end token, if reached).
        """
        if params.seed is not None:
            torch.manual_seed(params.seed)

        # PREFILL: whole prompt -> cache + scores for the first new token
        logits, cache = self.runner.prefill(input_ids)

        for _ in range(params.max_new_tokens):
            token_id = sample(logits, params.temperature, params.top_k, params.top_p).item()
            yield token_id

            if token_id in self.runner.eos_token_ids:
                return

            # DECODE: only the new token goes in; the cache supplies the rest
            logits, cache = self.runner.decode(token_id, cache)

    def generate_stream(self, messages: list[dict],
                        params: SamplingParams) -> Iterator[str]:
        """Yield the answer piece by piece, as it is generated."""
        input_ids = self.encode_messages(messages)
        generated: list[int] = []
        sent = ""   # text already yielded

        for token_id in self.generate_token_ids(input_ids, params):
            generated.append(token_id)
            text = self._decode(generated)

            # A character split across tokens decodes as "�" (the � symbol).
            # Wait for the next token to complete it before sending anything.
            if text.endswith("�"):
                continue

            new_text = text[len(sent):]
            if new_text:
                sent = text
                yield new_text

        # Send anything still held back at the end
        text = self._decode(generated)
        if len(text) > len(sent):
            yield text[len(sent):]

    def generate(self, messages: list[dict], params: SamplingParams) -> str:
        """Return the whole answer at once."""
        return "".join(self.generate_stream(messages, params))

    def _decode(self, token_ids: list[int]) -> str:
        # Decoding the full list every step is simple but O(n^2) overall.
        # Fine for now; real servers decode only a small window of recent tokens.
        return self.tokenizer.decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
