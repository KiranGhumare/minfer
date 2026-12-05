import time
import torch

max_new_tokens = 200
EOS_IDS = (151645, 151643)              # <|im_end|>, <|endoftext|>

input_ids = model_inputs.input_ids       # shape [1, 39]
prompt_len = input_ids.shape[1]

past = None                              # KV cache: empty at the start
next_input = input_ids                   # first step feeds the whole prompt
generated = []                           # new token IDs
step_times = []                          # time per step
cache_lens = []                          # tokens in the cache after each step

for step in range(max_new_tokens):
    start = time.perf_counter()

    with torch.no_grad():
        out = model(next_input, past_key_values=past, use_cache=True)

    # The model returns the cache with this step's K,V added
    past = out.past_key_values

    # Greedy pick from the LAST position's scores
    next_token = torch.argmax(out.logits[0, -1])

    torch.mps.synchronize()              # wait for the GPU before stopping the clock
    step_times.append(time.perf_counter() - start)

    token_id = next_token.item()
    generated.append(token_id)
    cache_lens.append(prompt_len + step + 1)

    # From now on, feed ONLY the new token, shaped [1, 1]
    next_input = next_token.view(1, 1)

    if token_id in EOS_IDS:
        break

# Results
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