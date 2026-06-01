"""Stochastic reserving: Mack's method and ODP bootstrap.

Thin wrappers around the `chainladder` package that return a tidy summary
dict per accident year plus aggregate uncertainty metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import chainladder as cl


def fit_mack(loss_triangle: cl.Triangle, tail: float = 1.003) -> dict:
    """Fit Mack chain ladder and return point estimates with standard errors.

    Mack's 1993 method gives a closed-form SE on the chain-ladder ultimate
    without requiring a distributional assumption. The SE decomposes into
    process risk (random future development) and parameter risk (uncertainty
    in the estimated LDFs).
    """
    dev = cl.Development().fit_transform(loss_triangle)
    dev = cl.TailConstant(tail=tail).fit_transform(dev)
    mack = cl.MackChainladder().fit(dev)

    ultimate = mack.ultimate_.to_frame()
    ultimate.index = [d.year for d in ultimate.index]

    ibnr = mack.ibnr_.to_frame()
    ibnr.index = [d.year for d in ibnr.index]

    se = mack.mack_std_err_.to_frame().fillna(0)
    se.index = [d.year for d in se.index]

    per_ay = pd.DataFrame({
        "Ultimate": ultimate.iloc[:, 0].values,
        "IBNR":     ibnr.iloc[:, 0].values,
        "StdErr":   se.iloc[:, 0].values,
    }, index=ultimate.index)
    per_ay["CV"] = per_ay["StdErr"] / per_ay["IBNR"].replace(0, np.nan)

    total_ibnr = float(mack.ibnr_.sum())
    total_se = float(mack.total_mack_std_err_.values.flatten()[0])

    return {
        "per_ay": per_ay,
        "total_ibnr": total_ibnr,
        "total_se": total_se,
        "total_cv": total_se / total_ibnr if total_ibnr else float("nan"),
        "model": mack,
    }


def bootstrap_odp(
    loss_triangle: cl.Triangle,
    tail: float = 1.003,
    n_sims: int = 10_000,
    random_state: int = 42,
) -> dict:
    """ODP bootstrap of the chain ladder for a full reserve distribution.

    Implements the England-Verrall (1999) bootstrap with the overdispersed
    Poisson model. Returns the full simulated IBNR distribution plus
    headline percentiles (VaR) and tail-conditional means (TVaR).
    """
    boot = cl.BootstrapODPSample(n_sims=n_sims, random_state=random_state)
    boot_tri = boot.fit_transform(loss_triangle)
    dev = cl.Development().fit_transform(boot_tri)
    dev = cl.TailConstant(tail=tail).fit_transform(dev)
    model = cl.Chainladder().fit(dev)

    sims = model.ibnr_.sum("origin").T.to_frame().squeeze().values

    percentiles = {}
    for p in [50, 75, 90, 95, 99, 99.5]:
        var = float(np.percentile(sims, p))
        tvar = float(sims[sims >= var].mean())
        percentiles[p] = {"VaR": var, "TVaR": tvar}

    return {
        "sims": sims,
        "mean": float(sims.mean()),
        "std": float(sims.std()),
        "cv": float(sims.std() / sims.mean()),
        "percentiles": percentiles,
        "model": model,
    }
