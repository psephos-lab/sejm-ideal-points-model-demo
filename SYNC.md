# Provenance / sync notes

This is a **self-contained snapshot** meant to let anyone clone, install, and
verify that the Sejm ideal-point model runs end-to-end (1-D and 2-D) for a
single term. It is **not** the canonical codebase.

- **Snapshot date:** 2026-06-11
- **Canonical model repo:** https://github.com/psephos-lab/sejm-ideal-points-model
- **Method write-up:** [`article/ARTICLE.md`](https://github.com/psephos-lab/sejm-ideal-points-model/blob/main/article/ARTICLE.md)

## What was copied verbatim from the research repo

| File          | Role                                            |
|---------------|-------------------------------------------------|
| `gibbs_nd.py` | N-D Gibbs sampler + Procrustes alignment helpers|
| `fetch_data.py` | Roll-call download + caching (api.sejm.gov.pl) |
| `visualize.py`  | Plot helpers + club colour map                 |
| `run.py`      | 1-D driver (import path adjusted, see below)    |

## What differs from the research repo (on purpose)

- **`gibbs.py` (refactored).** The 1-D Albert–Chib sampler is the research code,
  but its sweep — which is one inline block in the research repo — was split into
  three named full-conditional functions (`update_ideal_points`,
  `update_vote_params`, `standardize_scale`) so the hands-on write-up can quote
  each step as a readable, self-contained snippet. Behaviour is **identical**
  (same draws in the same RNG order; synthetic recovery correlation unchanged at
  0.985).
- **`anchor.py` (new).** The research repo kept `find_anchor_idx` inside
  `model.py`, which also carried an abandoned NUTS/numpyro path. That pulled in
  `jax` / `numpyro` for no reason here, so the single pure-NumPy helper was
  extracted into `anchor.py`. `run.py` / `run_2d.py` import it from there.
  **The demo therefore has no jax / numpyro dependency.**
- **`run_2d.py` (rewritten).** The research repo drives 2-D through an
  unattended orchestrator (`auto_2d.py`) that warm-starts and adds draws until
  R-hat passes a threshold. The demo does a single **fixed-length** run instead
  — predictable runtime, same estimator and same post-hoc identification
  (Procrustes alignment → orient dim1 to the 1-D axis → fix signs → R-hat on
  aligned draws). If R-hat is high, raise `--samples`.

## Re-syncing later

If the canonical sampler changes, re-copy the verbatim files above and
re-apply the two `from model import find_anchor_idx` → `from anchor import
find_anchor_idx` edits (in `run.py`). Nothing else here depends on research-repo
internals.
