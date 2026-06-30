"""SAAE Phase 3 — CAUSAL flow test: is the recovered month circle a feature the model *uses* cyclically?

Geometry can't tell the month circle from a coincidentally-round semantic blob (circles are pervasive).
The decisive test is causal: apply the circle's **flow** inside the model and see the behaviour advance by
the matching number of steps.  We recover the month plane V (2×4096) and its per-step generator R (a 2π/12
rotation along calendar order) at the month-token position, then hook a layer and rotate that token's
residual by k steps.  If the manifold is a genuine cyclic feature, steering month M by k makes the model
output month (M+k) mod 12 — a clean diagonal, INCLUDING the modular wrap Dec+1→Jan.  Controls steer the
same prompt in a random plane and the metals plane: a specific month-flow effect must NOT appear there.

Output (→ /kaggle/working): causal.json — per layer & condition (months / random / metals): the 12×12
predicted-month matrix, the steering fidelity, and baseline copy accuracy.  Self-contained.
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
METALS = ["gold", "silver", "iron", "copper", "steel", "bronze", "lead", "tin",
          "zinc", "nickel", "brass", "platinum"]                    # 12 (no canonical cycle) — specificity control
LAYERS = [3, 5, 7, 9, 11, 13]                                       # decoder layers to hook (months clean early)

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token
tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True).cuda().eval()


def month_ids(words):
    """Readout token id for each word as it is PREDICTED (leading space), and the single in-context id."""
    out_ids = [tok(" " + w, add_special_tokens=False).input_ids[-1] for w in words]
    in_ids = [tok(w, add_special_tokens=False).input_ids[-1] for w in words]
    return out_ids, in_ids


def build_plane(words, template, layer):
    """Month plane V (2×d, orthonormal rows) + calendar flow generator R at the WORD-token position."""
    prompts = [template.format(w) for w in words]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        hs = model(**enc, output_hidden_states=True).hidden_states[layer + 1]   # output of decoder `layer`
    _, in_ids = month_ids(words)
    pos = []                                                        # first occurrence of the word token per row
    for r, wid in enumerate(in_ids):
        ids = enc.input_ids[r].tolist()
        pos.append(ids.index(wid) if wid in ids else int(enc.attention_mask[r].sum()) - 1)
    H = torch.stack([hs[r, pos[r]] for r in range(len(words))]).float().cpu().numpy()  # (n, d)
    Hc = H - H.mean(0)
    _, _, Vt = np.linalg.svd(Hc, full_matrices=False)
    V = Vt[:2]                                                      # (2, d) orthonormal rows
    co = Hc @ V.T
    ang = np.arctan2(co[:, 1], co[:, 0])
    # generator: rotate by 2π/n following CALENDAR order (words are Jan..Dec); sign from the geometry's winding
    th = 2 * np.pi / len(words) * np.sign(_calendar_winding(ang))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return V.astype(np.float32), R.astype(np.float32), pos, in_ids


def _calendar_winding(ang):
    """Signed winding of the points taken in their given (calendar) order — sets the flow direction."""
    return float(np.sum(((np.diff(np.r_[ang, ang[0]]) + np.pi) % (2 * np.pi) - np.pi)))


def steered_logits(words, template, layer, V, R, k, out_ids):
    """Predicted-month distribution for each word after rotating its token's residual by k steps at `layer`."""
    prompts = [template.format(w) for w in words]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    _, in_ids = month_ids(words)
    last = (enc.attention_mask.sum(1) - 1).long()
    tgt = []
    for r, wid in enumerate(in_ids):
        ids = enc.input_ids[r].tolist()
        tgt.append(ids.index(wid) if wid in ids else int(last[r]))
    tgt = torch.tensor(tgt, device="cuda")
    Vt_ = torch.tensor(V, device="cuda"); Rk = torch.tensor(np.linalg.matrix_power(R, k), device="cuda")

    def hook(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        for r in range(hs.shape[0]):
            h = hs[r, tgt[r]].float()
            p = Vt_ @ h
            hs[r, tgt[r]] = (h + Vt_.t() @ (Rk @ p - p)).to(hs.dtype)   # rotate_in_plane (validated formula)
        return out

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            logits = model(**enc).logits[torch.arange(len(words)), last]      # (n, vocab) at readout position
    finally:
        handle.remove()
    return logits[:, out_ids].float().cpu().numpy()                          # (n, 12) month logits


# pick the elicitation template with the best baseline copy accuracy (model predicts the in-context month)
TEMPLATES = ["{}. The month is", "{0}. {0}. {0}. The month is", "Month: {}\nMonth:"]
out_ids, _ = month_ids(MONTHS)


def baseline_acc(template):
    V, R, _, _ = build_plane(MONTHS, template, LAYERS[0])
    lg = steered_logits(MONTHS, template, LAYERS[0], V, R, 0, out_ids)        # k=0 ⇒ no change
    return float(np.mean(np.argmax(lg, 1) == np.arange(12)))


best_t, best_a = None, -1.0
for t in TEMPLATES:
    try:
        a = baseline_acc(t)
        print(f"template {t!r}: baseline copy acc {a:.2f}")
        if a > best_a:
            best_t, best_a = t, a
    except Exception as e:
        print(f"template {t!r} failed: {e}")
TEMPLATE = best_t
print(f"using template {TEMPLATE!r} (baseline acc {best_a:.2f})")


def fidelity(pred):
    """Fraction of (M,k) where steering month M by k yields month (M+k) mod 12 — the causal-cycle signature."""
    n = pred.shape[0]
    return float(np.mean([[pred[m, k] == (m + k) % n for k in range(n)] for m in range(n)]))


results = {"template": TEMPLATE, "baseline_acc": best_a, "model": MODEL_ID, "layers": {}}
rng = np.random.default_rng(0)
for L in LAYERS:
    Vm, Rm, _, _ = build_plane(MONTHS, TEMPLATE, L)
    Vmet, Rmet, _, _ = build_plane(METALS, "{}. The metal is", L)
    Vrand = np.linalg.qr(rng.standard_normal((Vm.shape[1], 2)))[0].T.astype(np.float32)
    conds = {"months": (Vm, Rm), "random": (Vrand, Rm), "metals": (Vmet, Rm)}
    results["layers"][str(L)] = {}
    for name, (V, R) in conds.items():
        pred = np.zeros((12, 12), dtype=int)
        for k in range(12):
            lg = steered_logits(MONTHS, TEMPLATE, L, V, R, k, out_ids)
            pred[:, k] = np.argmax(lg, 1)
        fid = fidelity(pred)
        results["layers"][str(L)][name] = {"pred": pred.tolist(), "fidelity": fid}
        print(f"L{L:>2} {name:<7}: steering fidelity (predict M+k) = {fid:.2f}")

json.dump(results, open("/kaggle/working/causal.json", "w"), indent=2)
print("saved causal.json")
