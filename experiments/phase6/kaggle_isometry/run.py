"""SAAE Phase 6 — §2 flow-isometry on Llama-2-7b: does the recovered rotation preserve the Fisher metric?

Closure's *functional* twin. For each concept we recover its ring and measure two things:
  - cyclic_closure  ‖Rⁿ−I‖           (free, residual-static — the Phase-6 winner)
  - flow_isometry_defect              (does R preserve the pullback-Fisher metric: the metric's ORIENTATION
                                       rotates with the loop ⇒ a U(1) symmetry; needs the model)
The question: is flow-isometry a second, independent certifier (does it ALSO isolate months and reject the
ordered line numbers), and is the months U(1) symmetric *functionally* even though its spacing is irregular?

Output (→ /kaggle/working): isometry.json — per concept × layer: closure, isometry_defect. Self-contained.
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
from scipy.linalg import orthogonal_procrustes
from transformers import AutoTokenizer, AutoModelForCausalLM

# ── vendored certifiers (mirror saae.functional; self-contained for Kaggle) ───────────────────────────────
def softmax(z, axis=-1):
    z = np.asarray(z, float); z = z - z.max(axis=axis, keepdims=True); e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def _top2(X):
    Xc = np.asarray(X, float) - np.asarray(X, float).mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False); return Xc @ Vt[:2].T, Vt[:2]

def _order(X):
    P2, _ = _top2(X); return np.argsort(np.arctan2(P2[:, 1], P2[:, 0]))

def cyclic_closure(X):
    P2, _ = _top2(X); o = _order(X); P = P2[o]; Pn = P2[np.roll(o, -1)]
    R, _ = orthogonal_procrustes(P - P.mean(0), Pn - Pn.mean(0))
    return float(np.linalg.norm(np.linalg.matrix_power(R, len(P2)) - np.eye(2)))

def flow_isometry_defect(X, logits_fn, eps):
    X = np.asarray(X, float); n = len(X); o = _order(X); Xo = X[o]
    _, e = _top2(X)                                                  # e: (2, d) plane basis
    P = softmax(logits_fn(Xo))
    u1 = (logits_fn(Xo + eps * e[0]) - logits_fn(Xo - eps * e[0])) / (2 * eps)
    u2 = (logits_fn(Xo + eps * e[1]) - logits_fn(Xo - eps * e[1])) / (2 * eps)
    cov = lambda ua, ub: (P * ua * ub).sum(1) - (P * ua).sum(1) * (P * ub).sum(1)
    g = np.empty((n, 2, 2))
    g[:, 0, 0] = cov(u1, u1); g[:, 1, 1] = cov(u2, u2); g[:, 0, 1] = g[:, 1, 0] = cov(u1, u2)
    co = (Xo - Xo.mean(0)) @ e.T; ang = np.arctan2(co[:, 1], co[:, 0])
    gt = np.empty_like(g)
    for i in range(n):
        c, s = np.cos(ang[i]), np.sin(ang[i]); Ri = np.array([[c, -s], [s, c]])
        gt[i] = Ri.T @ g[i] @ Ri
    gbar = gt.mean(0)
    return float(np.mean([np.linalg.norm(gt[i] - gbar) for i in range(n)]) / (np.linalg.norm(gbar) + 1e-12))

# ── model + concepts ──────────────────────────────────────────────────────────
MODEL_ID = "NousResearch/Llama-2-7b-hf"
CONCEPTS = {
    "months":     ["January","February","March","April","May","June","July","August","September","October","November","December"],
    "numbers":    ["one","two","three","four","five","six","seven","eight","nine","ten"],
    "metals":     ["gold","silver","iron","copper","steel","bronze","lead","tin","zinc","nickel","brass","platinum"],
    "colors":     ["white","black","red","blue","yellow","green","brown","gray","pink","purple","orange"],
    "directions": ["north","south","east","west","North","South","East","West"],
    "random":     ["window","pencil","garden","rocket","butter","tiger","castle","violin","pillow","engine","candle","rubber"],
}
LAYERS = [8, 11]
FRAMES = ["{} is", "I think {} is", "The word {} means", "Here, {} refers to"]
CARRIER = "thing is"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token; tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True).cuda().eval()


def _wpos(enc, word):
    wid = tok(word, add_special_tokens=False).input_ids[-1]
    ids = enc.input_ids[0].tolist()
    return ids.index(wid) if wid in ids else int(enc.attention_mask[0].sum()) - 1


def recover_ring(words, layer):
    means = []
    for w in words:
        rows = []
        for fr in FRAMES:
            enc = tok(fr.format(w), return_tensors="pt").to("cuda")
            with torch.no_grad():
                hs = model(**enc, output_hidden_states=True).hidden_states[layer + 1][0]
            rows.append(hs[_wpos(enc, w)].float().cpu().numpy())
        means.append(np.mean(rows, 0))
    return np.stack(means)


def make_logits_fn(layer):
    base = tok(CARRIER, return_tensors="pt")
    pos = int(base.input_ids.shape[1]) - 2

    def logits_fn(Q):
        Q = np.atleast_2d(np.asarray(Q, float)); m = len(Q)
        enc = tok([CARRIER] * m, return_tensors="pt", padding=True).to("cuda")
        last = (enc.attention_mask.sum(1) - 1).long()
        qt = torch.tensor(Q, device="cuda", dtype=torch.float16)

        def hook(mod, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            for r in range(m):
                hs[r, pos] = qt[r]
            return out

        h = model.model.layers[layer].register_forward_hook(hook)
        try:
            with torch.no_grad():
                lg = model(**enc).logits[torch.arange(m), last]
        finally:
            h.remove()
        return lg.float().cpu().numpy()

    return logits_fn


results = {}
for layer in LAYERS:
    lf = make_logits_fn(layer)
    for name, words in CONCEPTS.items():
        X = recover_ring(words, layer)
        D = np.linalg.norm(X[:, None] - X[None], axis=-1); np.fill_diagonal(D, np.inf)
        eps = float(0.1 * np.median(D.min(1)))
        clos = cyclic_closure(X)
        iso = flow_isometry_defect(X, lf, eps)
        results[f"{name}@L{layer}"] = {"closure": clos, "isometry_defect": iso, "eps": eps, "n": len(words)}
        print(f"L{layer:2d} {name:10s} closure={clos:.3f}  isometry_defect={iso:.3f}")

with open("/kaggle/working/isometry.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nclosure (free) vs flow-isometry (functional): does isometry ALSO isolate months & reject numbers?")
for layer in LAYERS:
    print(f"  L{layer}: " + "  ".join(f"{n}: c={results[f'{n}@L{layer}']['closure']:.2f}/i={results[f'{n}@L{layer}']['isometry_defect']:.2f}" for n in CONCEPTS))
