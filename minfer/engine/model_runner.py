"""ModelRunner: owns the model and runs forward passes (prefill and decode)."""

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device() -> str:
    """Use the best available hardware: NVIDIA GPU, then Apple GPU, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str) -> torch.dtype:
    """GPUs are fast in half precision; most CPUs are not."""
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


class ModelRunner:
    def __init__(self, model_name: str, device: str | None = None,
                 dtype: torch.dtype | None = None):
        self.device = torch.device(device or pick_device())
        self.dtype = dtype or pick_dtype(self.device.type)

        start = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=self.dtype)
        self.model.to(self.device)
        self.model.eval()
        self.load_time = time.perf_counter() - start

        self.eos_token_ids = self._find_eos_ids()

    def _find_eos_ids(self) -> set[int]:
        """Token IDs that mean "stop" (for Qwen: <|im_end|> and <|endoftext|>)."""
        ids = set()
        gen_eos = self.model.generation_config.eos_token_id
        if isinstance(gen_eos, int):
            ids.add(gen_eos)
        elif gen_eos:
            ids.update(gen_eos)
        if self.tokenizer.eos_token_id is not None:
            ids.add(self.tokenizer.eos_token_id)
        return ids

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor):
        """Run the whole prompt at once and fill the KV cache.

        input_ids: shape [1, prompt_len]
        Returns (logits for the next token [vocab_size], kv_cache)
        """
        out = self.model(input_ids.to(self.device), use_cache=True)
        return out.logits[0, -1], out.past_key_values

    @torch.inference_mode()
    def decode(self, token_id: int, kv_cache):
        """Run ONE new token, reusing the cache for everything before it.

        Returns (logits for the next token [vocab_size], updated kv_cache)
        """
        x = torch.tensor([[token_id]], device=self.device)   # shape [1, 1]
        out = self.model(x, past_key_values=kv_cache, use_cache=True)
        return out.logits[0, -1], out.past_key_values

    def synchronize(self):
        """Wait for the GPU to finish; call before reading a timer."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()
