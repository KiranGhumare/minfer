from transformers import AutoModelForCausalLM, AutoTokenizer # importing some enabler which may download the model weights and arch for you
import torch
import torch.nn as nn
import time


class CausalAttention(nn.Module):

    def __init__(self, d_in, d_out):
        super().__init__()
        self.w_query = nn.Linear(d_in, d_out, bias=False)
        self.w_key = nn.Linear(d_in, d_out, bias=False)
        self.w_value = nn.Linear(d_in, d_out, bias=False)
        

    def forward (self, input):
        q = self.w_query(input)
        k = self.w_key(input)
        v = self.w_value(input)

        attn_scores = q @ k.T
        seq_len = input.shape[-2]
        mask = torch.triu(torch.ones(seq_len, seq_len, device=input.device), diagonal=1).bool()
        attn_scores = attn_scores.masked_fill(mask, -torch.inf)
        attn_scores = torch.softmax(attn_scores/(k.shape[-1]**0.5), dim = -1)
        print("attn_scores: ", attn_scores)
        context_vectors = attn_scores @ v
        print(context_vectors)

torch.manual_seed(123)
input = torch.randn(6, 3)
obj = CausalAttention(3, 2)
obj.forward(input)


model_name = "Qwen/Qwen2.5-0.5B-Instruct"
load_start_time = time.perf_counter()
model = AutoModelForCausalLM.from_pretrained(model_name,
                                             torch_dtype=torch.float16,
                                             device_map="mps") # what does this method do from_pretrained? what othe rvalues cann I put in torch_dtype and device_map?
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

prompt = "Give me a short introduction to large language model." # your prompt to model
messages = [
    {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
    {"role": "user", "content": prompt}
] # why is it written twice, also what is the difference between system and user?

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
) # understood this but what does tokenize and add_generation_prompt do?
print("text: ", text)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device) # if we were going to pass it to the tokenizer, why did we set tokenize to False? what is return_tensors = "pt"?
print("model_inputs.input_ids.shape: ", model_inputs.input_ids, model_inputs.input_ids.shape)
generate_start_time = time.perf_counter()
# generated_ids = model.generate(
#     **model_inputs,
#     max_new_tokens=50,
#     do_sample=False
# ) # what is this?

itr_times = []
seq_lens = []
max_new_tokens = 200
input_ids = model_inputs.input_ids
for _ in range(max_new_tokens):
    start_time = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids)

    # print("out: ", out.logits[-1], torch.argmax(out.logits[-1], dim=1))
    probs = torch.softmax(out.logits[0, -1], dim = 0)
    last_token_idx = torch.argmax(out.logits[0, -1])
    input_ids = torch.cat([input_ids, last_token_idx.view(1, 1)], dim=1)
    print("input_ids: ", input_ids.shape)
    new_token = tokenizer.decode(last_token_idx)
    if last_token_idx.item() in (151645, 151643):
        break
    torch.mps.synchronize()
    end_time = time.perf_counter()
    itr_time = end_time - start_time
    itr_times.append(itr_time)
    seq_lens.append(input_ids.shape[1])

print("itr_times: ", itr_times)

import matplotlib.pyplot as plt
plt.plot(seq_lens[1:], itr_times[1:])
plt.xlabel("sequence length"); plt.ylabel("step time (s)")
plt.show()

# torch.mps.synchronize()
# generate_end_time = time.perf_counter()
# elapsed = generate_end_time - generate_start_time
# new_tokens = generated_ids.shape[1] - model_inputs.input_ids.shape[1]
# print("elapsed time : ", elapsed)
# print("tokens/sec:", new_tokens / elapsed)
prompt_len = model_inputs.input_ids.shape[1]
generated_ids = input_ids[0, prompt_len:]
response = tokenizer.decode(generated_ids, skip_special_tokens=True)
# generated_ids = [
#     output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, input_ids)
# ]
print("generated_ids: ", generated_ids)
# response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print("Response: ", response)

ref = model.generate(**model_inputs, max_new_tokens=50,
                     do_sample=False, repetition_penalty=1.0)
ref_ids = ref[0, prompt_len:]
print(torch.equal(generated_ids, ref_ids))

