"""
Anchor selection for reflection identification.

The ideal-point model is invariant to reflection (x -> -x), so we pin one
high-turnout MP from a reference club to the positive half-axis. The Gibbs
sampler enforces x_anchor > 0 via a truncated-normal full conditional; this
fixes the otherwise arbitrary sign of the main axis so results are comparable
across runs.

This is the only piece the drivers need from the original `model.py`, which in
the research repo also carried an (abandoned) NUTS/numpyro path. Pulling just
this pure-numpy helper out keeps the demo free of jax / numpyro.
"""

import numpy as np


def find_anchor_idx(Y_raw: np.ndarray, mp_ids: list, mp_info,
                    anchor_club: str = "PiS") -> int:
    """Pick the row index of the anchor-club MP with the most observed votes."""
    n_votes_per_mp = (~np.isnan(Y_raw)).sum(axis=1)
    best_idx, best_count = 0, -1
    for i, mid in enumerate(mp_ids):
        club = mp_info.loc[mid, "club"] if mid in mp_info.index else ""
        if club == anchor_club and n_votes_per_mp[i] > best_count:
            best_idx, best_count = i, n_votes_per_mp[i]
    return best_idx
