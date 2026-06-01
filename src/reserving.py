"""Deterministic reserving methods: Chain Ladder, Bornhuetter-Ferguson, Cape Cod.

Each function returns a dict with per-accident-year ultimate losses and IBNR.
All three methods share the same upstream `cdfs` and `latest` inputs so they
can be directly compared.
"""
from __future__ import annotations

import numpy as np


def chain_ladder(latest_vals: np.ndarray, latest_lags: np.ndarray, cdfs: np.ndarray) -> dict:
    """Chain-ladder ultimate = latest observed loss × CDF to ultimate."""
    ultimate = latest_vals * cdfs[latest_lags]
    ibnr = ultimate - latest_vals
    return {"ultimate": ultimate, "ibnr": ibnr}


def bornhuetter_ferguson(
    latest_vals: np.ndarray,
    latest_lags: np.ndarray,
    cdfs: np.ndarray,
    premiums: np.ndarray,
    apriori_lr: float,
) -> dict:
    """Bornhuetter-Ferguson method.

    Ultimate = Latest + (1 - 1/CDF) × ELR × Premium

    The (1 - 1/CDF) term is the expected unreported percentage. BF anchors
    the unreported portion to an a priori expected loss ratio rather than
    extrapolating off the latest diagonal as chain ladder does.
    """
    pct_unreported = 1 - 1 / cdfs[latest_lags]
    expected_unreported = pct_unreported * apriori_lr * premiums
    ultimate = latest_vals + expected_unreported
    ibnr = ultimate - latest_vals
    return {"ultimate": ultimate, "ibnr": ibnr, "apriori_lr": apriori_lr}


def cape_cod(
    latest_vals: np.ndarray,
    latest_lags: np.ndarray,
    cdfs: np.ndarray,
    premiums: np.ndarray,
) -> dict:
    """Cape Cod (Stanard-Bühlmann) method.

    Derives the ELR endogenously from the data:
        ELR = sum(reported losses) / sum(premium × percent_reported)

    Then applies the same BF formula. Unlike BF, Cape Cod uses every
    accident year (weighted by used-up premium) rather than relying on
    a single externally chosen prior or a mature-year subset.
    """
    used_up_prem = premiums / cdfs[latest_lags]
    elr = latest_vals.sum() / used_up_prem.sum()
    pct_unreported = 1 - 1 / cdfs[latest_lags]
    ultimate = latest_vals + pct_unreported * elr * premiums
    ibnr = ultimate - latest_vals
    return {"ultimate": ultimate, "ibnr": ibnr, "elr": elr}


def weighted_selection(
    cl_ult: np.ndarray,
    bf_ult: np.ndarray,
    cc_ult: np.ndarray,
    latest_lags: np.ndarray,
    latest_vals: np.ndarray,
    max_lag: int = 9,
) -> dict:
    """Maturity-weighted blend of the three deterministic ultimates.

    Mature accident years get heavy weight on chain ladder (the data is
    nearly fully developed); green years get heavier weight on the
    prior-anchored methods. The weights scale linearly with maturity:

        w_CL = 0.20 + 0.80 * (lag / max_lag)
        w_BF = w_CC = (1 - w_CL) / 2

    So the greenest year (lag 0) has weights (0.20, 0.40, 0.40) and the
    most mature year has (1.00, 0.00, 0.00).
    """
    maturity = latest_lags / max_lag
    w_cl = 0.20 + 0.80 * maturity
    w_bf = (1 - w_cl) / 2
    w_cc = (1 - w_cl) / 2

    ultimate = w_cl * cl_ult + w_bf * bf_ult + w_cc * cc_ult
    ibnr = ultimate - latest_vals
    return {
        "ultimate": ultimate,
        "ibnr": ibnr,
        "weights": {"CL": w_cl, "BF": w_bf, "CC": w_cc},
    }
