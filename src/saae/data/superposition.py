"""Additive superposition of manifold charts (brief §5.1) — the Phase 1 data.

Each sample is a sparse sum ``x = Σ_{j∈S} embed_j(θ_j)`` of a few base manifolds drawn from a
fixed bank with random-orthonormal (≈ incoherent) embeddings.  A transport pair advances ONE
driven chart's coordinate by ``a`` while the other active charts are held fixed — so the
factoriality term has something to keep still and the router has something to route.
"""

from __future__ import annotations

import numpy as np

from .generators import build_zoo, rms_normalize, random_orthonormal


def make_coupled_circles(d: int, n: int, rng: np.random.Generator, regime: str = "independent",
                         winding: int = 1, noise_std: float = 1e-3):
    """Two circles A, B in superposition with a controlled *joint* distribution (reframed milestone).

    The factor subspaces are orthonormal blocks of one random frame (``Va ⟂ Vb``) — simulating
    Modell's deflated, orthogonal recovered subspaces — so ``X @ Va`` reads concept A's angle with
    no cross-talk.  The regime sets how A and B are glued:

    * ``"independent"`` — θ_B ⟂ θ_A: the joint manifold fills the **torus** (fiber = full circle).
    * ``"winding"``     — θ_B = ``winding``·θ_A: a **(1,n) sub-cycle** on the torus (fiber = a point).

    (The *twisted* regime — orientation-reversal monodromy, Klein/Möbius — is exhibited on the
    proven segment-fiber Möbius/cylinder objects in the driver, whose w₁ is the same obstruction.)
    Returns ``X (n,d)``, ``Va``/``Vb (d,2)``, ``thetaA``/``thetaB (n,)``.
    """
    Q = random_orthonormal(4, d, rng)                        # (d, 4) orthonormal columns
    Va, Vb = Q[:, :2], Q[:, 2:]
    thetaA = rng.uniform(0.0, 2 * np.pi, n)
    if regime == "independent":
        thetaB = rng.uniform(0.0, 2 * np.pi, n)
    elif regime == "winding":
        thetaB = (winding * thetaA) % (2 * np.pi)
    else:
        raise ValueError(f"unknown regime {regime!r} (use 'independent' or 'winding')")
    Pa = np.stack([np.cos(thetaA), np.sin(thetaA)], axis=1)
    Pb = np.stack([np.cos(thetaB), np.sin(thetaB)], axis=1)
    X = Pa @ Va.T + Pb @ Vb.T + noise_std * rng.standard_normal((n, d))
    return {"X": X, "Va": Va, "Vb": Vb, "thetaA": thetaA, "thetaB": thetaB,
            "regime": regime, "winding": winding}


def make_glued_circles(d: int, n: int, rng: np.random.Generator, twist: bool = False,
                       rho: float = 2.0, noise_std: float = 1e-3):
    """Two circles glued into a torus (``twist=False``) or a **Klein bottle** (``twist=True``).

    A genuine S¹-bundle over S¹ with a **round circle fiber** — closing milestone 1's fiber-type
    asymmetry (the twist there rode a segment fiber).  In R⁵,

        γ(φ,ψ) = (cos ψ, sin ψ·cos(φ/2·t), sin ψ·sin(φ/2·t),  ρ·cos φ, ρ·sin φ),   t = 1 if twist else 0

    The fiber (φ fixed, ψ ∈ [0,2π)) is a unit circle in span(e₁, cos(φ/2)e₂+sin(φ/2)e₃); that plane
    rotates with φ/2 when twisted, so once around the base loop reflects it — ``γ(φ+2π,ψ)=γ(φ,−ψ)``,
    the Klein identification (``w₁ ≠ 0``).  Without the twist the fiber plane is fixed → flat torus.
    Base ``(e₄,e₅)`` and fiber ``(e₁,e₂,e₃)`` embed in orthogonal blocks of one random frame, so the
    probe-style read-outs ``X @ Vbase`` / ``X @ Vfiber`` are clean.  Returns ``X (n,d)``,
    ``Vbase (d,2)``, ``Vfiber (d,3)``, ``phi``/``psi (n,)``.
    """
    phi = rng.uniform(0.0, 2 * np.pi, n)
    psi = rng.uniform(0.0, 2 * np.pi, n)
    half = 0.5 * phi if twist else np.zeros(n)
    clean = np.stack([np.cos(psi), np.sin(psi) * np.cos(half), np.sin(psi) * np.sin(half),
                      rho * np.cos(phi), rho * np.sin(phi)], axis=1)     # (n, 5)
    Vfull = random_orthonormal(5, d, rng)                               # (d, 5) orthonormal columns
    Vfiber, Vbase = Vfull[:, :3], Vfull[:, 3:]
    X = clean @ Vfull.T + noise_std * rng.standard_normal((n, d))
    return {"X": X, "Vbase": Vbase, "Vfiber": Vfiber, "phi": phi, "psi": psi, "twist": twist}


def make_coactivation_data(n_concepts: int, d: int, n: int, rng: np.random.Generator,
                           couplings, noise_std: float = 1e-3):
    """Sparse co-firing of concept-circles with fixed pairwise phase couplings (Milestone 2 data).

    ``couplings`` = list of ``(i, j, s, φ)``: whenever concepts ``i,j`` co-fire, ``θ_j = s·θ_i + φ``
    (``s=+1`` rotation, ``s=−1`` reflection).  **Each sample activates exactly one coupled pair**, so
    the concepts are never globally pinned — the pairwise couplings can compose with a genuine,
    un-gaugeable holonomy around a cycle (frustration is frozen by sparsity).  Subspaces are
    orthonormal blocks of one frame (no cross-talk).  Returns ``X (n,d)``, ``Vs`` (list of ``(d,2)``),
    ``active (n, n_concepts)`` bool, ``edges`` (the coupled pairs).
    """
    Q = random_orthonormal(2 * n_concepts, d, rng)
    Vs = [Q[:, 2 * k:2 * k + 2] for k in range(n_concepts)]
    pick = rng.integers(0, len(couplings), n)                  # one active coupling per sample
    X = np.zeros((n, d))
    active = np.zeros((n, n_concepts), bool)
    for e, (i, j, s, phi) in enumerate(couplings):
        sel = pick == e
        ti = rng.uniform(0.0, 2 * np.pi, int(sel.sum()))
        tj = s * ti + phi
        X[sel] += (np.stack([np.cos(ti), np.sin(ti)], 1) @ Vs[i].T
                   + np.stack([np.cos(tj), np.sin(tj)], 1) @ Vs[j].T)
        active[sel, i] = True
        active[sel, j] = True
    X += noise_std * rng.standard_normal((n, d))
    return {"X": X, "Vs": Vs, "active": active,
            "edges": [(i, j) for (i, j, s, phi) in couplings], "couplings": couplings}


def make_joint_manifold(d: int, n: int, rng: np.random.Generator, mode: str = "independent",
                        winding=(1, 1), twist=(0, 0), noise_std: float = 1e-3):
    """Three concept-circles as ONE joint manifold over a T² base (A,B) with fiber C (Milestone 2-geo).

    Strictly union-of-manifolds — dense geometric sampling, no sparse atoms.  Modes:

    * ``"independent"`` — θ_C free, no twist → the 3-torus **T³** (b₁=3).
    * ``"winding"``     — θ_C = ``winding[0]``·θ_A + ``winding[1]``·θ_B (C locked) → a **sub-2-torus**,
      a genuine compositional relation (C composes A,B) as a winding class over the base.
    * ``"bundle"``      — θ_C a free **circle** fiber whose plane reflects around a base loop per
      ``twist=(t_A,t_B) ∈ {0,1}²`` → the **(Z/2)² orientation lattice** (mixed-orientability
      3-manifolds; Klein around whichever base loop carries the twist).  Uses M1's circle-fiber Klein,
      the half-angle now ``h = (t_A·θ_A + t_B·θ_B)/2`` over the T² base.

    Base A,B in 2 dims each, fiber C in 3; orthonormal blocks of one frame ⇒ clean per-concept
    read-out.  Returns ``X (n,d)``, ``VA``/``VB (d,2)``, ``VC (d,3)``, ``thetaA``/``thetaB``/``thetaC``.
    """
    thetaA = rng.uniform(0.0, 2 * np.pi, n)
    thetaB = rng.uniform(0.0, 2 * np.pi, n)
    if mode == "winding":
        thetaC = (winding[0] * thetaA + winding[1] * thetaB) % (2 * np.pi)
        h = np.zeros(n)                                          # locked fiber: plane fixed
    elif mode in ("independent", "bundle"):
        thetaC = rng.uniform(0.0, 2 * np.pi, n)
        tA, tB = (0, 0) if mode == "independent" else twist
        h = 0.5 * (tA * thetaA + tB * thetaB)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    C = np.stack([np.cos(thetaC), np.sin(thetaC) * np.cos(h), np.sin(thetaC) * np.sin(h)], axis=1)
    clean = np.concatenate([np.stack([np.cos(thetaA), np.sin(thetaA)], 1),
                            np.stack([np.cos(thetaB), np.sin(thetaB)], 1), C], axis=1)   # (n, 7)
    Vfull = random_orthonormal(7, d, rng)
    X = clean @ Vfull.T + noise_std * rng.standard_normal((n, d))
    return {"X": X, "VA": Vfull[:, :2], "VB": Vfull[:, 2:4], "VC": Vfull[:, 4:7],
            "thetaA": thetaA, "thetaB": thetaB, "thetaC": thetaC, "mode": mode}


def make_bank(names, d: int, rng: np.random.Generator):
    """Fixed (manifold, embedding V, mu, sigma) per chart — random-orthonormal, ≈ incoherent."""
    zoo = build_zoo()
    bank = []
    for name in names:
        m = zoo[name]
        _, mu, sigma = rms_normalize(m.immerse(m.sample_theta(5000, rng)))
        bank.append({"m": m, "V": random_orthonormal(m.embed_dim, d, rng),
                     "mu": mu, "sigma": sigma, "name": name})
    return bank


def make_superposition_pairs(bank, n: int, rng, n_active: int = 2,
                             a_max: float = 0.5, noise_std: float = 1e-3):
    """``|S| = n_active`` active charts per sample; ``x'`` advances one driven chart by ``a``."""
    M = len(bank)
    d = bank[0]["V"].shape[0]
    active = np.zeros((n, M), bool)
    for i in range(n):
        active[i, rng.choice(M, n_active, replace=False)] = True
    c = np.array([rng.choice(np.flatnonzero(active[i])) for i in range(n)], dtype=int)
    a = rng.uniform(-a_max, a_max, n)

    X = np.zeros((n, d))
    Xp = np.zeros((n, d))
    for j, e in enumerate(bank):
        m, V, mu, sigma = e["m"], e["V"], e["mu"], e["sigma"]
        th = m.sample_theta(n, rng)
        contrib = ((m.immerse(th) - mu) / sigma) @ V.T
        drv = c == j
        th2 = th.copy()
        if m.has_flow:
            th2[drv, m.drive_coord] += a[drv]
        contrib2 = ((m.immerse(th2) - mu) / sigma) @ V.T
        mask = active[:, j][:, None]
        X += mask * contrib
        Xp += mask * np.where(drv[:, None], contrib2, contrib)
    X += noise_std * rng.standard_normal(X.shape)
    Xp += noise_std * rng.standard_normal(Xp.shape)
    return {"X": X, "Xp": Xp, "a": a, "c": c, "active": active}
