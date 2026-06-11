"""
2-D ideal-point estimation for the Sejm (fixed-length run).

A single Gibbs run of `--samples` draws/chain in two latent dimensions, with
the same post-hoc identification pipeline as the research model:

  1. The N-D sampler whitens X each sweep (generalized parameter expansion),
     which fixes scale/location but leaves rotation+reflection free.
  2. After sampling we Procrustes-align ALL draws (pooled across chains) to a
     common reference, then rotate beta into that same frame.
  3. Dimension 1 is oriented to the 1-D solution (results/draws{tag}.npz, from
     run.py); dimension 2 is whatever orthogonal split remains.
  4. Signs are fixed (anchor MP positive on dim1, most-extreme MP on dim2).
  5. R-hat is reported on the ALIGNED draws (the only meaningful way in 2-D).

This differs from the production orchestrator in one respect only: it does a
single fixed-length run instead of warm-start continuation until R-hat passes a
threshold. The estimator and identification are otherwise identical. For a
short demo, 1 run is predictable; if R-hat is high, raise --samples.

Run run.py for the SAME term first, so dimension 1 can be oriented to the 1-D
axis. Without it, the script still works but keeps the arbitrary Procrustes
orientation of dim1.

Usage:
  python run_2d.py --term term10 --samples 5000 --chains 4 --jobs 4

Outputs (tag = "" for term10, else _termN):
  results/ideal_points_2d{tag}.csv   mp_id, club, last_name, dim1/2 (+ sd, CI), rhat
  results/ideal_points_2d{tag}.png   club-coloured 2-D scatter
  results/draws_2d{tag}.npz          aligned x draws (C,S,n,D) + beta_mean
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import argparse
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import arviz as az

from fetch_data import fetch_rollcall, filter_rollcall
from gibbs_nd import (run_multichain_nd, align_draws, fix_signs,
                      target_rotate, _procrustes_R)
from anchor import find_anchor_idx
from visualize import CLUB_COLORS, DEFAULT_COLOR

RESULTS = "results"


def tag_for(term):
    return "" if term == "term10" else f"_{term}"


def load_1d_axis(term, n):
    """Posterior-mean 1-D ideal point for this term (to orient dim1), or None."""
    tag = tag_for(term)
    for p in (f"{RESULTS}/draws{tag}_x.npz", f"{RESULTS}/draws{tag}.npz"):
        if os.path.exists(p):
            try:
                x1 = np.load(p)["x"]            # (C, S, n)
                xm = x1.reshape(-1, x1.shape[-1]).mean(0)
                if xm.shape[0] == n:
                    return xm
            except Exception:
                pass
    return None


def rhat_per_dim(Xc):
    """Xc: (C, S, n, D) ALREADY aligned. Returns max R-hat for each dim."""
    D = Xc.shape[-1]
    out = []
    for d in range(D):
        idata = az.convert_to_datatree({"x": Xc[:, :, :, d]})
        out.append(float(np.nanmax(az.rhat(idata)["x"].values)))
    return out


def align_pool(x_raw):
    """x_raw (C, S, n, D) -> Procrustes-aligned (C, S, n, D) and ref mean (n, D)."""
    C, S, n, D = x_raw.shape
    fx, _ = align_draws(x_raw.reshape(C * S, n, D),
                        np.zeros((C * S, 1, D)), n_iter=4)
    return fx.reshape(C, S, n, D), fx.reshape(C * S, n, D).mean(0)


def write_outputs(term, x_pool, beta_mean, base_ref, anchor,
                  mp_ids, mp_info, vote_meta):
    tag = tag_for(term)
    C, S, n, D = x_pool.shape

    # final alignment of ALL x draws; bring beta_mean into the same frame
    flatX, new_ref = align_pool(x_pool)
    flatX = flatX.reshape(C * S, n, D)
    beta_a = beta_mean @ _procrustes_R(base_ref, new_ref)      # base -> aligned frame

    # orient dim1 to the 1-D solution (rotates x draws + beta identically)
    x1d = load_1d_axis(term, n)
    if x1d is not None:
        flatX, b3 = target_rotate(flatX, beta_a[None], x1d)
        beta_a = b3[0]
        print(f"[{term}] dim1 oriented to 1-D solution", flush=True)
    else:
        print(f"[{term}] no 1-D solution found (run.py first for a stable dim1); "
              f"keeping Procrustes orientation", flush=True)

    # sign convention per dim (anchor positive on dim1, most-extreme MP on dim2)
    flatX, b3 = fix_signs(flatX, beta_a[None], anchor)
    beta_a = b3[0]

    Xc = flatX.reshape(C, S, n, D)
    rd = rhat_per_dim(Xc)
    x_mean = flatX.mean(0)
    x_sd = flatX.std(0)
    x_lo = np.percentile(flatX, 5, axis=0)
    x_hi = np.percentile(flatX, 95, axis=0)
    rh_mp = np.maximum(
        az.rhat(az.convert_to_datatree({"x": Xc[:, :, :, 0]}))["x"].values,
        az.rhat(az.convert_to_datatree({"x": Xc[:, :, :, 1]}))["x"].values,
    )

    clubs = np.array([mp_info.loc[mid, "club"] if mid in mp_info.index else "?"
                      for mid in mp_ids])
    last_name = [mp_info.loc[mid, "last_name"] if mid in mp_info.index else ""
                 for mid in mp_ids]

    est = pd.DataFrame({
        "mp_id": mp_ids, "club": clubs, "last_name": last_name,
        "dim1": x_mean[:, 0], "dim2": x_mean[:, 1],
        "dim1_sd": x_sd[:, 0], "dim2_sd": x_sd[:, 1],
        "dim1_lo90": x_lo[:, 0], "dim1_hi90": x_hi[:, 0],
        "dim2_lo90": x_lo[:, 1], "dim2_hi90": x_hi[:, 1],
        "rhat": rh_mp,
    })
    est.to_csv(f"{RESULTS}/ideal_points_2d{tag}.csv", index=False)
    np.savez_compressed(f"{RESULTS}/draws_2d{tag}.npz",
                        x=Xc, beta_mean=beta_a, mp_ids=np.array(mp_ids))

    # which votes define dim 2 (descriptive)
    ang = np.degrees(np.arctan2(np.abs(beta_a[:, 1]), np.abs(beta_a[:, 0])))
    mag = np.hypot(beta_a[:, 0], beta_a[:, 1])
    score = np.abs(beta_a[:, 1]) * (mag > np.percentile(mag, 50))
    print(f"\n[{term}] R-hat final: dim1={rd[0]:.3f} dim2={rd[1]:.3f} "
          f"(N={C}x{S}={C*S})", flush=True)
    print(f"[{term}] --- top votes loading on DIMENSION 2 ---", flush=True)
    for j in np.argsort(score)[::-1][:10]:
        t = (vote_meta[j].get("topic") or vote_meta[j].get("title") or "")[:80]
        print(f"    b=({beta_a[j,0]:+.2f},{beta_a[j,1]:+.2f}) ang={ang[j]:.0f}deg | {t}",
              flush=True)

    # scatter
    fig, ax = plt.subplots(figsize=(11, 9))
    for c in sorted(set(clubs)):
        msk = clubs == c
        ax.scatter(x_mean[msk, 0], x_mean[msk, 1],
                   c=CLUB_COLORS.get(c, DEFAULT_COLOR), s=22, label=c, alpha=0.8,
                   edgecolors="white", linewidths=0.3)
    ax.axhline(0, color="k", lw=0.6, ls="--", alpha=0.4)
    ax.axvline(0, color="k", lw=0.6, ls="--", alpha=0.4)
    ax.set_xlabel("Wymiar 1 (główna oś)")
    ax.set_ylabel("Wymiar 2 (wtórny podział)")
    ax.set_title(f"Punkty idealne 2D — Sejm {term}")
    ax.legend(fontsize=8, ncol=2, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(f"{RESULTS}/ideal_points_2d{tag}.png", dpi=150)
    plt.close(fig)
    print(f"[{term}] DONE: saved ideal_points_2d{tag}.csv/.png + draws_2d{tag}.npz",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--term", default="term10", help="Sejm term, e.g. term10 or term9")
    ap.add_argument("--samples", type=int, default=5000, help="samples/chain (single run)")
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes (chains)")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--thin", type=int, default=2)
    a = ap.parse_args()
    term = a.term if a.term.startswith("term") else f"term{a.term}"
    os.makedirs(RESULTS, exist_ok=True)

    print(f"=== 2-D run: {term} | {a.chains} chains x {a.samples} samples "
          f"(warmup {a.warmup}, thin {a.thin}) ===", flush=True)
    data = filter_rollcall(fetch_rollcall(term=term, verbose=True))
    Y, mp_ids, mp_info, vote_meta = (data["Y"], data["mp_ids"],
                                     data["mp_info"], data["vote_meta"])
    n, m = Y.shape
    anchor = find_anchor_idx(Y, mp_ids, mp_info)
    print(f"[{term}] {n} MPs x {m} votes; anchor = "
          f"{mp_info.loc[mp_ids[anchor], 'last_name']}", flush=True)

    t0 = time.time()
    out = run_multichain_nd(Y, D=2, num_chains=a.chains, n_jobs=a.jobs,
                            num_warmup=a.warmup, num_samples=a.samples, thin=a.thin,
                            store_vote_params=True)
    x_pool = out["x"]                                   # (C, S, n, D), raw
    C, S, _, D = x_pool.shape

    # beta_mean in the base aligned frame (its ref = base_ref)
    fX, fB = align_draws(x_pool.reshape(C * S, n, D),
                         out["beta"].reshape(C * S, m, D), n_iter=4)
    base_ref = fX.mean(0)                               # (n, D)
    beta_mean = fB.mean(0)                              # (m, D), base frame
    del fX, fB, out
    print(f"[{term}] sampling done: {C} chains x {S} samples "
          f"({time.time()-t0:.0f}s)", flush=True)

    write_outputs(term, x_pool, beta_mean, base_ref, anchor,
                  mp_ids, mp_info, vote_meta)


if __name__ == "__main__":
    main()
