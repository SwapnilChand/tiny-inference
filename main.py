# ================================================================
#  tiny-inference: GPT-2 text generation with a KV cache
#
#   "The capital of France is"
#            |
#   [1] TOKENIZE    text -> token IDs              (tokenizer)
#            |
#   [2] PREFILL     whole prompt through model once
#            |        EMBED:   IDs -> rows of 768 numbers
#            |        LAYERS:  12 x [ ATTENTION -> MLP ]
#            |        LM HEAD: last row -> 50,257 scores
#            |        CACHE:   K,V notes saved for every token
#            v
#   [3] PICK        highest score = next token      (argmax)
#            |
#   [4] DECODE      feed ONLY the new token + cache
#            |      ...loop back to [3], 100 times
#            v
#   [5] DETOKENIZE  token IDs -> text               (decode)
# ================================================================

import time                      # to measure how fast generation runs
import torch                     # the maths library: tensors and matrix maths
from transformers import AutoTokenizer, AutoModelForCausalLM
# "Auto" reads config.json and picks the right class (here, GPT-2)
# "CausalLM" = predicts the next token, can only look backwards

model_name = "gpt2"              # repo name on the Hugging Face Hub (124M params)

# Tokenizer: vocab.json + merges.txt (BPE), text <-> token IDs
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Model: wiring (code inside transformers) + weights (~500 MB, cached)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()                     # inference mode: dropout off

# ---- [1] TOKENIZE ----------------------------------------------
prompt = "The capital of France is"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids
# shape 1 x 5 -> one sentence, five token IDs; "pt" = PyTorch tensor

past = None                      # KV cache: empty before the first pass
ids = input_ids                  # first pass feeds the whole prompt (prefill)

start = time.perf_counter()
for _ in range(100):             # outer loop: 100 passes = 100 new tokens
    # ---- [2] PREFILL (pass 1) / [4] DECODE (later passes) --------
    with torch.no_grad():        # no gradients: we use, not train
        out = model(ids, past_key_values=past, use_cache=True)
        # inside: embed -> 12 layers (attention + MLP) -> LM head

    past = out.past_key_values   # keep the K,V notes for next time

    # ---- [3] PICK ------------------------------------------------
    next_id = out.logits[0, -1].argmax()
    # logits[0, -1] = sentence 0, last row -> 50,257 scores
    # argmax = ID with the highest score (greedy decoding)

    # Append the new token to the full text (glue along columns)
    input_ids = torch.cat([input_ids, next_id.view(1, 1)], dim=1)

    # Next pass feeds ONLY the new token; the cache holds the rest.
    # Feeding input_ids here instead = duplicate cache = crash at 1,024
    ids = next_id.view(1, 1)

# ---- [5] DETOKENIZE --------------------------------------------
print(tokenizer.decode(input_ids[0]))
print(f"{time.perf_counter() - start:.2f}s")
# baseline without cache: 14.82s | with cache: 4.10s (~3.6x faster)
