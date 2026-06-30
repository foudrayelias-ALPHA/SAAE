"""SAAE Phase 6 — §1 functional-geometry certifier on Llama-2-7b: dissolve the precision wall with ONE metric.

Phase 3 needed three hand-built filters + a full behavioural steering sweep to separate the causal month
circle from 245 coincidental rings.  §1 (vault: `Functional Geometry of LLM Computation`) replaces that
with one criterion in the model's **own** geometry — the pullback-Fisher metric: a ring is functional iff
walking it makes the model's **output distribution wind once** (cycle, not merely move) and stepping along
it is **Fisher-active**.  Prediction: months passes, metals fails (it moves the output — gold≠silver — but
does not cycle it), random fails (inert).  If months separates from metals here, geometry alone has
reproduced the Phase-3 causal verdict.

For each concept we recover its ring (per-member residual at the concept-token position, frame-averaged, at
LAYER) and build `logits_fn` = patch a query residual into a fixed carrier prompt at that position, run the
real tail, read the next-token distribution.  `certify_ring` (vendored below — identical to
`saae.functional.certify`, validated test-first in tests/test_functional_certify.py) consumes it.

Output (→ /kaggle/working): phase6.json (per concept × layer: winding, tangent_energy, salience,
functional) + rings.npz (recovered X and output dists P, for offline figures).  Self-contained.
"""
import os, json, glob, subprocess, sys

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

# ── vendored functional certifier (mirrors saae.functional; kept self-contained for Kaggle) ───────────────
def softmax(z, axis=-1):
    z = np.asarray(z, float); z = z - z.max(axis=axis, keepdims=True); e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def fisher_quadratic(u, p):                       # vᵀg v = Var_{k∼p}(u_k), u = Jv
    u = np.asarray(u, float); p = np.asarray(p, float); p = p / p.sum(-1, keepdims=True)
    return (p * u * u).sum(-1) - (p * u).sum(-1) ** 2

def hellinger_embed(P):
    P = np.clip(np.asarray(P, float), 0, None); P = P / P.sum(-1, keepdims=True); return np.sqrt(P)

def _wrap(d): return (np.asarray(d) + np.pi) % (2 * np.pi) - np.pi

def _net_winding(P2):
    c = P2.mean(0); a = np.arctan2(P2[:, 1] - c[1], P2[:, 0] - c[0])
    return float(np.sum(_wrap(np.diff(np.concatenate([a, a[:1]])))) / (2 * np.pi))

def _top2(X):
    Xc = np.asarray(X, float) - np.asarray(X, float).mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False); return Xc @ Vt[:2].T, Vt[:2].T

def _cyclic_order(X):
    P2, _ = _top2(X); ang = np.arctan2(P2[:, 1], P2[:, 0]); return np.argsort(ang)

def functional_winding(X, logits_fn, order, spread_tol=1e-3):
    P = softmax(logits_fn(np.asarray(X)[order])); H = hellinger_embed(P); Hc = H - H.mean(0)
    if np.linalg.norm(Hc, axis=1).max() < spread_tol: return 0.0, P     # flat output: no trajectory
    _, _, Vt = np.linalg.svd(Hc, full_matrices=False); return abs(_net_winding(Hc @ Vt[:2].T)), P

def tangent_fisher_energy(X, logits_fn, order, eps):
    Xo = np.asarray(X)[order]; P = softmax(logits_fn(Xo))
    T = (np.roll(Xo, -1, 0) - np.roll(Xo, 1, 0)) / 2.0
    T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)
    U = (logits_fn(Xo + eps * T) - logits_fn(Xo - eps * T)) / (2 * eps)
    return fisher_quadratic(U, P)

def certify_ring(X, logits_fn, eps, winding_thresh=0.7, n_random=6, seed=0):
    X = np.asarray(X, float); rng = np.random.default_rng(seed); order = _cyclic_order(X)
    w, P = functional_winding(X, logits_fn, order)
    E = tangent_fisher_energy(X, logits_fn, order, eps); e_mean = float(np.mean(E))
    Xo = X[order]; _, plane = _top2(X); rand_E = []
    for _ in range(n_random):
        a = rng.standard_normal(2); v = plane @ (a / (np.linalg.norm(a) + 1e-12)); v = np.tile(v, (len(Xo), 1))
        u = (logits_fn(Xo + eps * v) - logits_fn(Xo - eps * v)) / (2 * eps)
        rand_E.append(float(np.mean(fisher_quadratic(u, softmax(logits_fn(Xo))))))
    base = float(np.mean(rand_E)) + 1e-12; floor = 0.25 * base
    return {"winding": float(w), "tangent_energy": e_mean, "salience": float(e_mean / base),
            "energy_uniformity": float(1 - np.std(E) / (e_mean + 1e-12)),
            "functional": bool(w >= winding_thresh and e_mean >= floor)}, P

# ── model + concepts ──────────────────────────────────────────────────────────
MODEL_ID = "NousResearch/Llama-2-7b-hf"
CONCEPTS = {
    "months": ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"],
    "metals": ["gold", "silver", "iron", "copper", "steel", "bronze", "lead", "tin",
               "zinc", "nickel", "brass", "platinum"],              # 12, no canonical cycle (specificity control)
    "random": ["window", "pencil", "garden", "rocket", "butter", "tiger",
               "castle", "violin", "pillow", "engine", "candle", "rubber"],  # inert control
}
LAYERS = [5, 8, 11]                                                 # months clean early; L11 was best causal (P3)
FRAMES = ["{} is", "I think {} is", "The word {} means", "Here, {} refers to"]   # neutral, frame-averaged ring
CARRIER = "{} is"                                                   # logits_fn carrier (patch the {} slot)

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token; tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True).cuda().eval()


def _word_pos(enc, word):
    """Position of `word`'s last sub-token in each row (first occurrence)."""
    wid = tok(word, add_special_tokens=False).input_ids[-1]
    pos = []
    for r in range(enc.input_ids.shape[0]):
        ids = enc.input_ids[r].tolist()
        pos.append(ids.index(wid) if wid in ids else int(enc.attention_mask[r].sum()) - 1)
    return pos


def recover_ring(words, layer):
    """Ring points X (n, d): each member's residual at its token position, averaged over neutral frames."""
    means = []
    for w in words:
        rows = []
        for fr in FRAMES:
            enc = tok(fr.format(w), return_tensors="pt").to("cuda")
            with torch.no_grad():
                hs = model(**enc, output_hidden_states=True).hidden_states[layer + 1][0]
            rows.append(hs[_word_pos(enc, w)[0]].float().cpu().numpy())
        means.append(np.mean(rows, 0))
    return np.stack(means)                                          # (n, d)


def make_logits_fn(layer):
    """logits_fn: (m, d) query residuals → (m, V) next-token logits, by patching the carrier's slot at `layer`."""
    slot = CARRIER.format("thing")                                 # "thing is" → [BOS, thing, is]
    base = tok(slot, return_tensors="pt")
    pos = int(base.input_ids.shape[1]) - 2                         # the patched token (just before final "is")

    def logits_fn(Q):
        Q = np.atleast_2d(np.asarray(Q, float)); m = len(Q)
        enc = tok([slot] * m, return_tensors="pt", padding=True).to("cuda")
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
        return lg.float().cpu().numpy()                            # (m, V)

    return logits_fn


# ── certify every concept at every layer ──────────────────────────────────────
results, saved = {}, {}
for layer in LAYERS:
    lf = make_logits_fn(layer)
    for name, words in CONCEPTS.items():
        X = recover_ring(words, layer)
        # data-scaled finite-difference step: 10% of the median nearest-neighbour chord
        D = np.linalg.norm(X[:, None] - X[None], axis=-1); np.fill_diagonal(D, np.inf)
        eps = float(0.1 * np.median(D.min(1)))
        res, P = certify_ring(X, lf, eps=eps, seed=0)
        res["eps"] = eps
        results[f"{name}@L{layer}"] = res
        saved[f"{name}@L{layer}_X"] = X.astype(np.float16)
        saved[f"{name}@L{layer}_P"] = P.astype(np.float32)
        print(f"L{layer:2d} {name:7s}  winding={res['winding']:.2f}  energy={res['tangent_energy']:.3g}  "
              f"salience={res['salience']:.2f}  -> functional={res['functional']}")

with open("/kaggle/working/phase6.json", "w") as f:
    json.dump(results, f, indent=2)
np.savez_compressed("/kaggle/working/rings.npz", **saved)
print("\nVERDICT (months should be the ONLY functional cycle):")
for layer in LAYERS:
    row = {n: results[f"{n}@L{layer}"]["functional"] for n in CONCEPTS}
    print(f"  L{layer}: " + ", ".join(f"{n}={v}" for n, v in row.items()))
