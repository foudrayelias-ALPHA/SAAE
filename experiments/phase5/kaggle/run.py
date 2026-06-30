"""SAAE Phase 5 — natural-corpus extraction for CO-FIRING (where established manifolds overlap in use).

To glue manifolds by activation overlap we need a corpus where concepts genuinely co-occur, so co-firing
reflects the model *using* two manifolds together — not the single-word subspace overlap (which conflates
geometry with co-use).  We run a slice of WikiText (unbiased natural text) through Llama-2-7b and save the
**per-token** residual at one layer, with each token's string and its line id (so firing can be aggregated
to the context).  Local `cofiring.py` then computes each established manifold's firing per token, the
co-firing graph across contexts (vs a token-shuffle null), and glues the consistently co-firing manifolds.

Output (→ /kaggle/working): token_acts.npy (n_tokens, 4096) fp16 · tokens.json · line_ids.npy · meta.json
"""
import os, json, subprocess, sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
_gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                      capture_output=True, text=True).stdout
print("GPU:", _gpu.strip())
if "P100" in _gpu:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    "torch==2.4.1", "torchvision==0.19.1", "torchaudio==2.4.1",
                    "--index-url", "https://download.pytorch.org/whl/cu121"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=False)

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

MODEL_ID = "NousResearch/Llama-2-7b-hf"
LAYER = 8                                         # residual stream layer (months/days circles are clean here)
MAX_LEN = 48
MAX_TOKENS = 130_000

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token
tok.padding_side = "right"

ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
lines = []
for t in ds["text"]:
    t = t.strip()
    if len(t) >= 50 and not t.startswith("="):    # drop blanks and section headers
        lines.append(t)
    if len(lines) >= 3000:
        break
print(f"corpus: {len(lines)} WikiText lines")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True, output_hidden_states=True).cuda().eval()

acts, toks, lids, bs, total = [], [], [], 16, 0
with torch.no_grad():
    for li in range(0, len(lines), bs):
        batch = lines[li:li + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to("cuda")
        hs = model(**enc).hidden_states[LAYER]                       # (b, seq, 4096)
        am = enc.attention_mask.bool()
        for r in range(hs.shape[0]):
            pos = am[r].nonzero(as_tuple=True)[0]
            ids = enc.input_ids[r][pos].tolist()
            acts.append(hs[r, pos].float().cpu().numpy().astype(np.float16))
            toks.extend(tok.convert_ids_to_tokens(ids))
            lids.extend([li + r] * len(pos))
        total = len(lids)
        if li % (bs * 10) == 0:
            print(f"  line {li}/{len(lines)}  tokens {total}")
        if total >= MAX_TOKENS:
            break

acts = np.concatenate(acts, 0)
np.save("/kaggle/working/token_acts.npy", acts)
np.save("/kaggle/working/line_ids.npy", np.array(lids, dtype=np.int32))
with open("/kaggle/working/tokens.json", "w") as f:
    json.dump(toks, f)
with open("/kaggle/working/meta.json", "w") as f:
    json.dump({"model": MODEL_ID, "layer": LAYER, "n_tokens": int(acts.shape[0]),
               "n_lines": int(max(lids) + 1), "d_model": int(acts.shape[1]), "source": "wikitext-2-raw"}, f, indent=2)
print("saved token_acts", acts.shape, "from", int(max(lids) + 1), "lines")
