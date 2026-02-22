"""NumPy/CPU compute backend."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuronchat.backends.base import ComputeBackend


class NumpyBackend(ComputeBackend):
    """CPU compute backend using NumPy."""

    def cal_expr_by_group(self, df, gene_used, mean_method=None):
        raise NotImplementedError("Will be implemented in Task 6")

    def cal_prob_mtx(self, df, sender, receiver, lig_genes, lig_groups,
                     lig_coeffs, rec_genes, rec_groups, rec_coeffs,
                     method=None, K=0.5, mean_method=None):
        raise NotImplementedError("Will be implemented in Task 7")

    def permutation_test(self, df, sender, receiver, lig_genes, lig_groups,
                         lig_coeffs, rec_genes, rec_groups, rec_coeffs,
                         M=100, fdr=0.05, method=None, K=0.5,
                         mean_method=None):
        raise NotImplementedError("Will be implemented in Task 8")
