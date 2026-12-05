from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import torch.nn as nn
import time
from minfer.scripts.sampler import sample

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
load_start_time = time.perf_counter()
model = AutoModelForCausalLM.from_pretrained(model_name,
                                             torch_dtype=torch.float16,
                                             device_map="mps")
load_end_time = time.perf_counter()
print("time taken: ", load_end_time-load_start_time)
print("dtype: ", model.dtype)
print("device: ", model.device)

# Parameter count
num_params = sum(p.numel() for p in model.parameters())
print("num_params: ", num_params)

# Weight memory
mem_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
print("weight memory (GB): ", mem_bytes/1e9)

tokenizer = AutoTokenizer.from_pretrained(model_name) 

prompt = "Give me a short introduction to large language model."
messages = [
    {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
    {"role": "user", "content": prompt}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
print("model_inputs.input_ids.shape: ", model_inputs.input_ids.shape)

max_new_tokens = 200
EOS_IDS = (151645, 151643)              # <|im_end|>, <|endoftext|>

input_ids = model_inputs.input_ids       # shape [1, 39]
prompt_len = input_ids.shape[1]

past = None                              # KV cache: empty at the start
next_input = input_ids                   # first step feeds the whole prompt
generated = []                           # new token IDs
step_times = []                          # time per step
cache_lens = []                          # tokens in the cache after each step

generate_start_time = time.perf_counter()

for step in range(max_new_tokens):
    start = time.perf_counter()

    with torch.no_grad():
        out = model(next_input, past_key_values=past, use_cache=True)

    # The model returns the cache with this step's K,V added
    past = out.past_key_values

    # Greedy pick from the LAST position's scores
    next_token = sample(out.logits[0, -1], temperature=0.7, top_k=20, top_p=0.8)

    torch.mps.synchronize()              # wait for the GPU before stopping the clock
    step_times.append(time.perf_counter() - start)

    token_id = next_token.item()
    generated.append(token_id)
    cache_lens.append(prompt_len + step + 1)

    # From now on, feed ONLY the new token, shaped [1, 1]
    next_input = next_token.view(1, 1)

    if token_id in EOS_IDS:
        break

print("Response:", tokenizer.decode(generated, skip_special_tokens=True))
print(f"Prefill (step 0, {prompt_len} tokens): {step_times[0]*1000:.1f} ms  ← TTFT")
decode_times = step_times[1:]
if decode_times:
    avg = sum(decode_times) / len(decode_times)
    print(f"Decode avg: {avg*1000:.1f} ms/token  ← TPOT  ({1/avg:.1f} tokens/sec)")

# Match test against Hugging Face
ref = model.generate(**model_inputs, max_new_tokens=max_new_tokens,
                     do_sample=False, repetition_penalty=1.0)
ref_ids = ref[0, prompt_len:].tolist()
print("Matches generate():", generated == ref_ids)


import matplotlib.pyplot as plt
plt.plot(cache_lens[1:], decode_times)
plt.xlabel("sequence length"); plt.ylabel("step time (s)")
plt.title("With KV cache")
plt.show()


