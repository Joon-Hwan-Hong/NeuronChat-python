"""NumPy/CPU compute backend."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuronchat.backends.base import ComputeBackend


class NumpyBackend(ComputeBackend):
    """CPU compute backend using NumPy."""

    def cal_expr_by_group(self, df, gene_used, mean_method=None):
        groups_sorted = sorted(df["cell_subclass"].unique())
        n_groups = len(groups_sorted)
        n_genes = len(gene_used)
        result = np.empty((n_groups, n_genes), dtype=np.float64)

        for i, group in enumerate(groups_sorted):
            mask = df["cell_subclass"] == group
            group_data = df.loc[mask, gene_used].values  # (n_cells_in_group, n_genes)

            if mean_method == "mean":
                result[i, :] = group_data.mean(axis=0)
            else:
                q1 = np.quantile(group_data, 0.25, axis=0, method="linear")
                q2 = np.quantile(group_data, 0.50, axis=0, method="linear")
                q3 = np.quantile(group_data, 0.75, axis=0, method="linear")
                result[i, :] = 0.25 * q1 + 0.5 * q2 + 0.25 * q3

        return result, groups_sorted

    def cal_prob_mtx(self, df, sender, receiver, lig_genes, lig_groups,
                     lig_coeffs, rec_genes, rec_groups, rec_coeffs,
                     method=None, K=0.5, mean_method=None):
        raise NotImplementedError("Will be implemented in Task 7")

    def permutation_test(self, df, sender, receiver, lig_genes, lig_groups,
                         lig_coeffs, rec_genes, rec_groups, rec_coeffs,
                         M=100, fdr=0.05, method=None, K=0.5,
                         mean_method=None):
        raise NotImplementedError("Will be implemented in Task 8")
