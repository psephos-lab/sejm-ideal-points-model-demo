# Sejm ideal-points model — demo

A minimal, self-contained snapshot of the Bayesian ideal-point model of the
Polish Sejm. Clone it, install a handful of pure-Python dependencies, and run
the **1-D** and **2-D** estimators for one term end-to-end — from raw roll-call
votes (downloaded live from the official Sejm API) to ideal-point estimates,
convergence diagnostics, and plots.

The goal here is **verification, not full reproduction**: confirm that the
method described in the article actually runs and produces sensible output. The
canonical codebase, the data pipeline, and the full multi-term results live in
the main repository.

- **Method (long form):** [`sejm-ideal-points-model/article/ARTICLE.md`](https://github.com/psephos-lab/sejm-ideal-points-model/blob/main/article/ARTICLE.md)
- **Main repo:** https://github.com/psephos-lab/sejm-ideal-points-model
- **Snapshot provenance:** see [`SYNC.md`](./SYNC.md)

---

## The model in one paragraph

Each MP *i* gets a latent position *xᵢ*; each vote *j* gets a discrimination
*βⱼ* and a difficulty *αⱼ*. The probability that MP *i* votes "yes" on vote *j*
is **Φ(βⱼ·xᵢ − αⱼ)** (a 2-parameter probit IRT / spatial-voting model). Positions
are estimated with an **Albert–Chib data-augmentation Gibbs sampler**, which
makes every full conditional Gaussian or truncated-Gaussian and sidesteps the
curved geometry that defeats HMC on perfectly party-line votes. The sampler is
plain NumPy/SciPy — **no jax, no numpyro**.

---

## Quick start (3 steps)

```bash
# 1. install
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. 1-D estimate (downloads + caches the term's roll-call votes on first run)
python run.py --term term10

# 3. 2-D estimate (run AFTER step 2 — it orients dim 1 to the 1-D axis)
python run_2d.py --term term10
```

`--term` defaults to `term10` (X kadencja, since 2023). Any term from `term5`
to `term10` works. Outputs land in `results/`; cached votes in `data/`. Neither
directory is committed.

> **Order matters.** Run `run.py` before `run_2d.py` for the same term: the 2-D
> driver reads `results/draws{tag}.npz` to orient its first dimension to the
> stable 1-D solution. Run 2-D alone and it still works, but dim 1 keeps an
> arbitrary orientation.

---

## What you get

**1-D (`run.py`)**

| File | Contents |
|------|----------|
| `results/ideal_points{tag}.csv` | per-MP position, 90% CI, R-hat |
| `results/draws{tag}.npz`        | raw posterior draws (also consumed by `run_2d.py`) |
| `results/ideal_points{tag}.png` | MPs on the main axis, coloured by club |
| `results/club_distributions{tag}.png` | per-club position densities |
| `results/trace{tag}.png`        | trace plots for a few MPs |

**2-D (`run_2d.py`)**

| File | Contents |
|------|----------|
| `results/ideal_points_2d{tag}.csv` | per-MP (dim1, dim2) + CIs + R-hat |
| `results/draws_2d{tag}.npz`        | aligned draws + vote loadings (β) |
| `results/ideal_points_2d{tag}.png` | 2-D scatter, coloured by club |

(`{tag}` is empty for `term10`, otherwise `_termN`, e.g. `_term9`.)

The console also prints the votes that load most strongly on **dimension 2** —
the secondary cleavage left over once the main government–opposition axis is
accounted for.

---

## Tuning

| Flag | Default | Notes |
|------|---------|-------|
| `--term`    | `term10` | `term5` … `term10` |
| `--samples` | 2000 (1-D) / 5000 (2-D) | draws per chain |
| `--chains`  | 4 | independent chains |
| `--jobs`    | 4 | chains run in parallel (one process each) |
| `--warmup`  | 1000 | burn-in (discarded) |

**Convergence:** aim for R-hat ≲ 1.05–1.1 on every dimension. If the printed
R-hat is high, raise `--samples` and re-run. The 2-D run reports R-hat on
**Procrustes-aligned** draws — the only meaningful way in 2-D, where the sampler
leaves rotation+reflection free until post-hoc identification.

**Runtime:** a full term on a modern laptop is on the order of minutes (1-D) to
tens of minutes (2-D), dominated by the number of votes in the term. The first
run also spends time downloading roll-calls; subsequent runs read the cache in
`data/`.

---

## Identification (why signs/axes are stable)

- **Scale & location:** unit-variance prior on *x*.
- **Reflection (1-D):** one high-turnout reference-club MP (the *anchor*, see
  `anchor.py`) is pinned to the positive half-axis.
- **Rotation + reflection (2-D):** fixed *after* sampling — Procrustes-align all
  draws to a common frame, orient dim 1 to the 1-D solution, then fix per-axis
  signs. The sign of each axis is a convention, not a claim.

---

## Notes & caveats

- The axis is recovered **purely from voting patterns** — no ideological labels
  are fed in. What it represents (often government–opposition) is interpretation
  after the fact.
- Positions are standardized (SD = 1), so values are not confined to [−1, 1];
  cohesive, extreme clubs sit further out.
- Uncertainty grows for MPs who vote rarely.
- This snapshot trades the research repo's warm-start orchestration for a single
  fixed-length 2-D run. Estimator and identification are identical; see
  [`SYNC.md`](./SYNC.md).

---

## License

MIT — see [`LICENSE`](./LICENSE). Roll-call data comes from the official
[api.sejm.gov.pl](https://api.sejm.gov.pl).
