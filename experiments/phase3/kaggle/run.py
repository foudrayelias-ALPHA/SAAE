"""SAAE Phase 3 — extract a broad, UNSUPERVISED word-cloud of Llama-2-7b residual activations.

The discovery front end (bitter-lesson honest): no concept is chosen and no grid is labelled.  We take a
broad set of *single-token, real English words* (frequency-ranked via ``wordfreq`` — both lower- and
capitalized forms, so " Monday"/" January" are eligible without being singled out), drop each into a few
neutral frames, and save the **frame-averaged** residual at the word's token, at **every layer**.  The
local ``find_rings.py`` then groups the cloud and certifies which groups are rings (b₁ = 1) — days,
months, numbers, … emerge from geometry alone, named only at the very end.

Output (→ /kaggle/working):  word_acts.npy (n_words, n_layers, 4096) fp16  ·  words.json  ·  meta.json
"""
import os, json, subprocess, sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# P100 (sm_60) guard — reinstall a torch build with sm_60 BEFORE importing torch (T4 flag isn't always honored).
_gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                      capture_output=True, text=True).stdout
print("GPU:", _gpu.strip())
if "P100" in _gpu:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    "torch==2.4.1", "torchvision==0.19.1", "torchaudio==2.4.1",
                    "--index-url", "https://download.pytorch.org/whl/cu121"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wordfreq"], check=False)

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from wordfreq import top_n_list

MODEL_ID = "NousResearch/Llama-2-7b-hf"          # ungated, byte-identical mirror of meta-llama/Llama-2-7b-hf
N_WORDS = 6000                                    # cap on single-token surfaces (keeps the cloud + RAM sane)
FRAMES = [                                        # neutral, concept-agnostic; word is the FINAL token
    "The word is {}", "Here is a word: {}", "I am thinking of the word {}",
    "Consider the word {}", "An example of a word is {}",
]

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token
tok.padding_side = "right"


def single_token(word):
    """True iff ``word`` is ONE Llama token.  SentencePiece prepends the '▁' metaspace itself, so the
    bare word encodes exactly as it appears mid-sentence (after a space) — do NOT add a manual space."""
    return len(tok(word, add_special_tokens=False).input_ids) == 1


# Broad-filtered single-token vocabulary: frequency-ranked English words, lower- AND capitalized forms.
seen, words = set(), []
for w in top_n_list("en", 40000):
    if len(w) < 3 or not w.isalpha():
        continue
    for bare in (w, w.capitalize()):             # "monday" and "Monday" both eligible; days/months ride in here
        if bare in seen:
            continue
        if single_token(bare):
            seen.add(bare); words.append(bare)
    if len(words) >= N_WORDS:
        break
ex = [(w, tok(w, add_special_tokens=False).input_ids) for w in words[:5]]
print(f"vocabulary: {len(words)} single-token words; sample id check {ex}")
print(f"  sanity — day/month present? {[d for d in ('Monday','January','Friday','December') if d in seen]}")
if len(words) < 100:
    raise SystemExit(f"vocabulary filter produced only {len(words)} words — aborting before the GPU run")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True, output_hidden_states=True).cuda().eval()

n = len(words)
acc, bs = None, 32
with torch.no_grad():
    for fi, frame in enumerate(FRAMES):
        sents = [frame.format(w) for w in words]
        for i in range(0, n, bs):
            enc = tok(sents[i:i + bs], return_tensors="pt", padding=True).to("cuda")
            hs = torch.stack(model(**enc).hidden_states, dim=1)         # (b, L, seq, 4096)
            last = (enc.attention_mask.sum(1) - 1).long()              # index of the word's (final) token
            idx = last.view(-1, 1, 1, 1).expand(-1, hs.shape[1], 1, hs.shape[3])
            vec = hs.gather(2, idx).squeeze(2).float().cpu().numpy()    # (b, L, 4096)
            if acc is None:
                acc = np.zeros((n, vec.shape[1], vec.shape[2]), dtype=np.float32)
            acc[i:i + len(vec)] += vec
        print(f"  frame {fi + 1}/{len(FRAMES)} done")

acc /= len(FRAMES)                                                      # frame-average (denoise the frame nuisance)
acts = acc.astype(np.float16)
np.save("/kaggle/working/word_acts.npy", acts)
with open("/kaggle/working/words.json", "w") as f:
    json.dump(words, f)
with open("/kaggle/working/meta.json", "w") as f:
    json.dump({"model": MODEL_ID, "n_words": n, "n_frames": len(FRAMES), "frames": FRAMES,
               "shape": list(acts.shape), "layers": acts.shape[1], "d_model": acts.shape[2],
               "position": "word_token", "aggregation": "frame_mean"}, f, indent=2)
print("saved word_acts", acts.shape, "for", n, "words")
