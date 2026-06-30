"""SAAE Phase 6 — CAUSAL gold standard: is each concept's recovered rotation R a causal FLOW?

The bake-off's ground truth. For each concept we recover its plane V + per-step rotation R (2π/n along the
concept's natural order) and, in the copy-scaffold "{m}. The X is" (model strongly copies m), steer m's
token residual by R^k at a layer. If R is a causal cyclic flow the prediction advances to the k-th successor
(dose-response: advance ≈ k). This is the Phase-3 month test generalized to 6 concepts so we can ask the
decisive question: **does the free static `cyclic_closure` predict which concepts are causal flows/cycles?**

Concepts (natural order where one exists):
  months (calendar), numbers (counting), directions (compass N-E-S-W) — candidate flows;
  metals, colors, random — negative controls (no natural successor).

Output (→ /kaggle/working): causal.json — per concept × layer: baseline copy acc, dose_response[k]
(mean forward advance vs steer k), and causal_flow_score (Spearman of advance vs k). Self-contained.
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
CONCEPTS = {
    "months":     (["January","February","March","April","May","June","July","August",
                    "September","October","November","December"], "{}. The month is"),
    "numbers":    (["one","two","three","four","five","six","seven","eight","nine","ten"], "{}. The number is"),
    "directions": (["north","east","south","west"], "{}. The direction is"),     # compass order
    "metals":     (["gold","silver","iron","copper","steel","bronze","lead","tin"], "{}. The metal is"),
    "colors":     (["white","black","red","blue","yellow","green","brown","gray"], "{}. The color is"),
    "random":     (["window","pencil","garden","rocket","butter","tiger","castle","violin"], "{}. The word is"),
}
LAYERS = [8, 11]

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token; tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True).cuda().eval()


def member_ids(words):
    out_ids = [tok(" " + w, add_special_tokens=False).input_ids[-1] for w in words]   # predicted (leading space)
    in_ids = [tok(w, add_special_tokens=False).input_ids[-1] for w in words]          # in-context last subtoken
    return out_ids, in_ids


def _wrap(d): return (np.asarray(d) + np.pi) % (2 * np.pi) - np.pi


def build_plane(words, template, layer):
    """Plane V (2,d) + per-step rotation R advancing the GIVEN (natural) order, at the word-token position."""
    prompts = [template.format(w) for w in words]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        hs = model(**enc, output_hidden_states=True).hidden_states[layer + 1]
    _, in_ids = member_ids(words)
    pos = [enc.input_ids[r].tolist().index(in_ids[r]) if in_ids[r] in enc.input_ids[r].tolist()
           else int(enc.attention_mask[r].sum()) - 1 for r in range(len(words))]
    H = torch.stack([hs[r, pos[r]] for r in range(len(words))]).float().cpu().numpy()
    Hc = H - H.mean(0); _, _, Vt = np.linalg.svd(Hc, full_matrices=False); V = Vt[:2]
    co = Hc @ V.T; ang = np.arctan2(co[:, 1], co[:, 0])
    th = 2 * np.pi / len(words) * np.sign(np.sum(_wrap(np.diff(np.r_[ang, ang[0]]))))   # advance natural order
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return V.astype(np.float32), R.astype(np.float32)


def steered_pred(words, template, layer, V, R, k, out_ids):
    """Predicted member index for each member after rotating its token residual by k steps at `layer`."""
    prompts = [template.format(w) for w in words]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    _, in_ids = member_ids(words)
    last = (enc.attention_mask.sum(1) - 1).long()
    tgt = torch.tensor([enc.input_ids[r].tolist().index(in_ids[r]) if in_ids[r] in enc.input_ids[r].tolist()
                        else int(last[r]) for r in range(len(words))], device="cuda")
    Vt_ = torch.tensor(V, device="cuda"); Rk = torch.tensor(np.linalg.matrix_power(R, k), device="cuda")

    def hook(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        for r in range(hs.shape[0]):
            h = hs[r, tgt[r]].float(); p = Vt_ @ h
            hs[r, tgt[r]] = (h + Vt_.t() @ (Rk @ p - p)).to(hs.dtype)
        return out

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            logits = model(**enc).logits[torch.arange(len(words)), last]
    finally:
        handle.remove()
    return np.argmax(logits[:, out_ids].float().cpu().numpy(), axis=1)        # predicted member index per member


def dose_corr(k, dose):
    """Pearson of advance(dose) vs steer k. +1 = clean dose-response flow; 0 = flat (blob); <0 = backward.
    Pearson (not rank corr) so a CONSTANT dose — the blob signature — correctly scores 0 (zero variance)."""
    a = np.asarray(k, float) - np.mean(k); b = np.asarray(dose, float) - np.mean(dose)
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


results = {}
for layer in LAYERS:
    for name, (words, template) in CONCEPTS.items():
        n = len(words); out_ids, _ = member_ids(words)
        V, R = build_plane(words, template, layer)
        pred0 = steered_pred(words, template, layer, V, R, 0, out_ids)
        copy_acc = float(np.mean(pred0 == np.arange(n)))
        dose = []
        for k in range(n):
            predk = steered_pred(words, template, layer, V, R, k, out_ids)
            advance = (predk - np.arange(n)) % n                              # forward steps each member moved
            dose.append(float(np.mean(advance)))
        score = dose_corr(np.arange(n), dose)                                 # does advance track k?
        results[f"{name}@L{layer}"] = {"n": n, "copy_acc": copy_acc, "dose": dose, "causal_flow_score": score}
        print(f"L{layer:2d} {name:10s} copy={copy_acc:.2f} flow_score={score:+.2f} dose={[round(x,1) for x in dose]}")

with open("/kaggle/working/causal.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nCAUSAL FLOW SCORES (Pearson advance-vs-k; high ⇒ steering R advances the prediction):")
for layer in LAYERS:
    print(f"  L{layer}: " + "  ".join(f"{n}={results[f'{n}@L{layer}']['causal_flow_score']:+.2f}" for n in CONCEPTS))
