"""SAAE Phase 2 — extract Llama-2-7b residual-stream activations for the days-of-week concept.

Self-contained Kaggle script kernel: generates a day-final weekday corpus, runs Llama-2-7b
(ungated HF mirror) in fp16, and saves the **last-token** residual stream at **every layer** (a layer
sweep — we pick the sharpest circle locally).  Output: activations.npy (n, n_layers, 4096) fp16 +
labels.npy (day index 0=Mon..6=Sun) + meta.json.  Reads nothing; writes to /kaggle/working.
"""
import os, json, subprocess, sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# P100 (sm_60) guard: Kaggle's preinstalled torch is built for sm_70+; reinstall a build with sm_60
# BEFORE importing torch if we landed on a P100 (the T4 accelerator flag is not always honored).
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

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TEMPLATES = [
    "I will see you on {}", "The meeting is scheduled for {}", "We are leaving next {}",
    "She was born on a {}", "The party will be held on {}", "Let's grab lunch this {}",
    "The package should arrive by {}", "He starts his new job on {}", "Our flight departs early {}",
    "The store is closed every {}", "They got married last {}", "The exam takes place on {}",
    "I always do laundry on {}", "The concert is happening this {}", "We have a deadline next {}",
    "The doctor can see you on {}", "Football practice is every {}", "The report is due by {}",
    "Grandma visits us each {}", "The festival begins on {}", "My favorite day has always been {}",
    "We rescheduled the call to {}", "The library reopens on {}", "Payday falls on {}",
    "The kids have swimming on {}", "Our anniversary is this coming {}", "The interview was moved to {}",
    "I'm fasting until {}", "The market only runs on {}", "He promised to call me on {}",
    "The new episode airs every {}", "We planted the garden last {}", "The rent is due next {}",
    "Choir rehearsal happens on {}", "The results come out on {}", "I booked the appointment for {}",
    "The bakery bakes fresh bread on {}", "Their guests arrive on {}", "The road closes for repairs on {}",
    "We celebrate it every {}", "The shipment left the warehouse on {}", "Classes resume on {}",
    "The committee meets each {}", "I'd rather not work on {}", "The trash gets collected on {}",
    "The museum offers free entry on {}", "We usually fly home on {}", "The contract expires this {}",
    "She teaches yoga every {}", "The game was postponed to {}", "Breakfast with the team is on {}",
    "The renovation starts next {}", "He always sleeps in on {}", "The newsletter goes out every {}",
    "Our book club meets on {}", "The clinic is open late on {}", "The wedding rehearsal is on {}",
    "I plan to finish it by {}", "The bus runs a holiday schedule on {}", "We moved into the house last {}",
    "The lecture series continues on {}", "The farmers market opens on {}", "They announced the layoffs on {}",
    "My shift ends early on {}", "The choir sings at the service on {}", "The deadline got pushed to {}",
    "We always order pizza on {}", "The pool is reserved for lessons on {}",
    "The board votes on the budget on {}", "I'll be traveling all day on {}",
]

sentences, labels = [], []
for di, day in enumerate(DAYS):
    for t in TEMPLATES:
        sentences.append(t.format(day))
        labels.append(di)
print(f"corpus: {len(sentences)} sentences ({len(TEMPLATES)} templates x {len(DAYS)} days)")

MODEL_ID = "NousResearch/Llama-2-7b-hf"          # ungated, byte-identical mirror of meta-llama/Llama-2-7b-hf
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token
tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True, output_hidden_states=True).cuda().eval()

acts, bs = [], 16
with torch.no_grad():
    for i in range(0, len(sentences), bs):
        enc = tok(sentences[i:i + bs], return_tensors="pt", padding=True).to("cuda")
        hs = torch.stack(model(**enc).hidden_states, dim=1)            # (b, n_layers, seq, 4096)
        last = (enc.attention_mask.sum(1) - 1).long()                 # index of last real token
        idx = last.view(-1, 1, 1, 1).expand(-1, hs.shape[1], 1, hs.shape[3])
        acts.append(hs.gather(2, idx).squeeze(2).float().cpu().numpy().astype(np.float16))
        if i % (bs * 5) == 0:
            print(f"  {i + len(enc.input_ids)}/{len(sentences)}")

acts = np.concatenate(acts, 0)
np.save("/kaggle/working/activations.npy", acts)
np.save("/kaggle/working/labels.npy", np.array(labels, dtype=np.int64))
with open("/kaggle/working/meta.json", "w") as f:
    json.dump({"model": MODEL_ID, "days": DAYS, "n": len(sentences),
               "n_templates": len(TEMPLATES), "shape": list(acts.shape),
               "layers": acts.shape[1], "d_model": acts.shape[2], "position": "last_token"}, f, indent=2)
print("saved activations", acts.shape, "labels", len(labels))
