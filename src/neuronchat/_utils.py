"""Shared utility functions."""

from __future__ import annotations

import numpy as np


def bh_fdr_filter(
    prob_mtx: np.ndarray, pvalue: np.ndarray, fdr: float
) -> np.ndarray:
    """Apply Benjamini-Hochberg FDR correction and filter probability matrix.

    Matches the R implementation exactly:
        pvalue_v_sort <- sort.int(pvalue_v, decreasing=FALSE, index.return=TRUE)
        alpha_i <- fdr * (1:length(pvalue_v)) / length(pvalue_v)
        k <- which(pvalue_v_sort$x < alpha_i)
        prob_mtx_sig[pvalue_v_sort$ix[k]] <- prob_mtx[pvalue_v_sort$ix[k]]
    """
    # Flatten column-major to match R's c() which is column-major
    pvalue_v = pvalue.ravel(order="F")
    n = len(pvalue_v)

    sort_idx = np.argsort(pvalue_v, kind="stable")
    pvalue_sorted = pvalue_v[sort_idx]

    alpha_i = fdr * np.arange(1, n + 1) / n

    passes = pvalue_sorted < alpha_i
    kept_sorted_positions = np.where(passes)[0]

    net = np.zeros_like(prob_mtx)
    if len(kept_sorted_positions) > 0:
        original_indices = sort_idx[kept_sorted_positions]
        flat_prob = prob_mtx.ravel(order="F")
        flat_net = net.ravel(order="F")
        flat_net[original_indices] = flat_prob[original_indices]
        # Reshape back (ravel with order='F' returns a copy, so write back)
        net = flat_net.reshape(prob_mtx.shape, order="F")

    return net
