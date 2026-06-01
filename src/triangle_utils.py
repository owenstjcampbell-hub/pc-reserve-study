"""Triangle construction and development-factor helpers.

These are the same primitives the chainladder package gives you, written out
explicitly so the mechanics are readable. Used in the deterministic notebook
and as a sanity check against the package implementation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_triangle(
    df: pd.DataFrame,
    *,
    origin_col: str = "AccidentYear",
    dev_col: str = "DevelopmentLag",
    value_col: str = "CumPaidLoss",
    eval_year: int | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Pivot a long-format loss dataframe into a cumulative triangle.

    Parameters
    ----------
    df : long-format dataframe with one row per (origin, dev) cell
    origin_col : column holding the accident year
    dev_col    : column holding the development lag (1, 2, ..., n)
    value_col  : column holding the cumulative loss
    eval_year  : if given, NaN out cells representing future periods
                 (i.e., origin + lag - 1 > eval_year), simulating an
                 as-of-eval_year valuation

    Returns
    -------
    (triangle, accident_years) where triangle is an (n_origin x n_dev)
    numpy array with NaN for unobserved cells.
    """
    pivot = (
        df.pivot_table(index=origin_col, columns=dev_col, values=value_col)
        .sort_index()
    )
    accident_years = pivot.index.tolist()
    triangle = pivot.values.astype(float)

    if eval_year is not None:
        for i, ay in enumerate(accident_years):
            for j in range(triangle.shape[1]):
                lag = j + 1
                if ay + lag - 1 > eval_year:
                    triangle[i, j] = np.nan

    return triangle, accident_years


def calc_ata_factors(triangle: np.ndarray) -> np.ndarray:
    """Volume-weighted age-to-age (link) factors from a cumulative triangle.

    Uses the classic chain-ladder estimator: f_k = sum(C_{i,k+1}) / sum(C_{i,k})
    over accident years where both cells are observed.
    """
    n_dev = triangle.shape[1]
    factors = np.empty(n_dev - 1)
    for k in range(n_dev - 1):
        curr = triangle[:, k]
        nxt = triangle[:, k + 1]
        mask = ~np.isnan(curr) & ~np.isnan(nxt)
        factors[k] = nxt[mask].sum() / curr[mask].sum()
    return factors


def cumulative_dev_factors(ata: np.ndarray, tail: float = 1.0) -> np.ndarray:
    """Cumulative development factors (CDFs) to ultimate, including tail.

    cdfs[k] is what you multiply the value at age k by to project to ultimate.
    The last element is the tail factor itself (applied from the oldest age).
    """
    all_factors = np.append(ata, tail)
    return np.cumprod(all_factors[::-1])[::-1]


def latest_diagonal(triangle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract the latest observed value and lag (0-indexed) for each origin."""
    latest_vals = np.empty(triangle.shape[0])
    latest_lags = np.empty(triangle.shape[0], dtype=int)
    for i, row in enumerate(triangle):
        idx = np.where(~np.isnan(row))[0]
        if len(idx) == 0:
            latest_vals[i] = np.nan
            latest_lags[i] = -1
        else:
            latest_lags[i] = idx[-1]
            latest_vals[i] = row[idx[-1]]
    return latest_vals, latest_lags
