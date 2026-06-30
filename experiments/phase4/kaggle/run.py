"""SAAE Phase 4 — co-presentation extraction for the JOINT topology of months × days-of-week (M1, real).

The original goal on a real LLM: glue two recovered concept-circles and read the joint manifold.  We
co-present BOTH a month and a weekday in each prompt over the full **independent** 12×7 grid (templates
that don't force a valid date; mixed day-first / month-first), and save the residual at the **concept-token
positions** — the month-word's last token and the day-word's last token — at every layer, averaged over
templates per (month, day) cell.

Why concept tokens, not a sentence-final summary: at the final token the *salient/recent* concept swamps the
other (we measured day eta² ≈ 0.90 vs month ≈ 0.09 there), so the joint read is ill-posed.  Each circle is
cleanly represented at its OWN token (Phase 3), and co-presentation lets us test whether the month-token is
**invariant to the co-present day** (and vice-versa) — the genuine product-torus test.

Output (→ /kaggle/working): joint_acts.npy (84, 2, n_layers, 4096) fp16 [pos 0 = day-token, 1 = month-token]
· month_labels.npy · day_labels.npy · meta.json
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

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "NousResearch/Llama-2-7b-hf"
MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TEMPLATES = [
    "We will meet on {day} in {month}.",
    "The ceremony falls in {month} on a {day}.",
    "She arrives on a {day} sometime in {month}.",
    "Back in {month}, it happened on a {day}.",
    "We gather every {day} throughout {month}.",
    "During {month}, practice is on a {day}.",
    "He was hired on a {day} in {month}.",
    "In {month} the market opens each {day}.",
    "Our appointment is set for a {day} in {month}.",
    "Across {month}, deliveries arrive on a {day}.",
]

tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
tok.pad_token = tok.eos_token
tok.padding_side = "right"


def last_token_pos(prompt_ids, word):
    """Index of the last token of `word` in prompt_ids.  SentencePiece prepends the '▁' metaspace itself,
    so the BARE word tokenizes exactly as it appears mid-sentence (after a space) — do NOT add a space."""
    wid = tok(word, add_special_tokens=False).input_ids
    n = len(wid)
    for i in range(len(prompt_ids) - n, -1, -1):
        if prompt_ids[i:i + n] == wid:
            return i + n - 1
    return -1                                                   # not found → caught by the guard below


sentences, cell, day_pos, mon_pos = [], [], [], []
for mi, month in enumerate(MONTHS):
    for di, day in enumerate(DAYS):
        for t in TEMPLATES:
            s = t.format(day=day, month=month)
            ids = tok(s).input_ids
            sentences.append(s); cell.append(mi * 7 + di)
            day_pos.append(last_token_pos(ids, day)); mon_pos.append(last_token_pos(ids, month))
cell = np.array(cell); day_pos = np.array(day_pos); mon_pos = np.array(mon_pos)
n_cells = 12 * 7
print(f"corpus: {len(sentences)} prompts = {n_cells} cells × {len(TEMPLATES)} templates")
for j in (0, 1, 3):
    print(f"  '{sentences[j]}' day_tok@{day_pos[j]} month_tok@{mon_pos[j]}")
n_fail = int(np.sum(day_pos < 0) + np.sum(mon_pos < 0))
n_same = int(np.sum(day_pos == mon_pos))
print(f"position check: {n_fail} not-found, {n_same} day==month (should both be 0)")
if n_fail or n_same:
    raise SystemExit(f"position finding broken (fail={n_fail}, same={n_same}) — aborting before the GPU run")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True, output_hidden_states=True).cuda().eval()

acc, cnt, bs = None, np.zeros(n_cells), 16
with torch.no_grad():
    for i in range(0, len(sentences), bs):
        enc = tok(sentences[i:i + bs], return_tensors="pt", padding=True).to("cuda")
        hs = torch.stack(model(**enc).hidden_states, dim=1)        # (b, n_layers, seq, 4096)
        for r in range(hs.shape[0]):
            j = i + r
            dvec = hs[r, :, day_pos[j], :].float().cpu().numpy()   # (n_layers, 4096)
            mvec = hs[r, :, mon_pos[j], :].float().cpu().numpy()
            if acc is None:
                acc = np.zeros((n_cells, 2, hs.shape[1], hs.shape[3]), dtype=np.float32)
            acc[cell[j], 0] += dvec; acc[cell[j], 1] += mvec; cnt[cell[j]] += 1
        if i % (bs * 10) == 0:
            print(f"  {i + hs.shape[0]}/{len(sentences)}")

acc /= cnt[:, None, None, None]                                   # mean over templates per cell
acts = acc.astype(np.float16)
np.save("/kaggle/working/joint_acts.npy", acts)
np.save("/kaggle/working/month_labels.npy", np.repeat(np.arange(12), 7))
np.save("/kaggle/working/day_labels.npy", np.tile(np.arange(7), 12))
with open("/kaggle/working/meta.json", "w") as f:
    json.dump({"model": MODEL_ID, "months": MONTHS, "days": DAYS, "n_cells": n_cells,
               "n_templates": len(TEMPLATES), "shape": list(acts.shape), "layers": acts.shape[2],
               "positions": ["day_token", "month_token"], "aggregation": "template_mean",
               "grid": "independent 12x7"}, f, indent=2)
print("saved joint_acts", acts.shape)
