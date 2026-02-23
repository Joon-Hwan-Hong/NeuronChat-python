"""PyTorch/GPU compute backend."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from neuronchat._utils import bh_fdr_filter
from neuronchat.backends.base import ComputeBackend


class TorchBackend(ComputeBackend):
    """GPU compute backend using PyTorch.

    cal_expr_by_group and cal_prob_mtx delegate to the CPU NumpyBackend.

    permutation_test computes each of the M permuted probability matrices
    on CPU (via NumpyBackend.cal_prob_mtx), then transfers all M matrices
    to GPU in a single batch for the final comparison and p-value
    computation. The GPU is used for the batched element-wise comparison
    (M x n_sender x n_receiver) rather than M individual comparisons.

    NOTE: A future optimization could batch the full group-expression
    computation on GPU as a single (M x n_groups x n_genes) tensor
    operation, which would provide substantially more GPU speedup.
    """

    def __init__(self, device: str = "cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. Install PyTorch with CUDA support "
                "or use device='cpu'."
            )
        self.device = torch.device(device)
        # Use NumpyBackend for single-shot computations
        from neuronchat.backends.numpy_backend import NumpyBackend
        self._cpu = NumpyBackend()

    def cal_expr_by_group(self, df, gene_used, mean_method=None):
        return self._cpu.cal_expr_by_group(df, gene_used, mean_method)

    def cal_prob_mtx(self, df, sender, receiver, lig_genes, lig_groups,
                     lig_coeffs, rec_genes, rec_groups, rec_coeffs,
                     method=None, K=0.5, mean_method=None):
        return self._cpu.cal_prob_mtx(
            df, sender, receiver, lig_genes, lig_groups, lig_coeffs,
            rec_genes, rec_groups, rec_coeffs, method, K, mean_method,
        )

    def permutation_test(self, df, sender, receiver, lig_genes, lig_groups,
                         lig_coeffs, rec_genes, rec_groups, rec_coeffs,
                         M=100, fdr=0.05, method=None, K=0.5,
                         mean_method=None, seed=None):
        # Compute observed on CPU
        obs = self._cpu.cal_prob_mtx(
            df, sender, receiver, lig_genes, lig_groups, lig_coeffs,
            rec_genes, rec_groups, rec_coeffs, method, K, mean_method,
        )
        prob_mtx = obs["prob_mtx"]

        fc_lig = obs["ligand_score"].max() - obs["ligand_score"].min()
        fc_rec = obs["receptor_score"].max() - obs["receptor_score"].min()
        fc = max(fc_lig, fc_rec)

        if M == 0 or prob_mtx.max() == 0:
            return {
                "net": prob_mtx.copy(),
                "pvalue": np.full_like(prob_mtx, np.nan),
                "net0": prob_mtx.copy(),
                "FC": fc,
                "info": prob_mtx.sum(),
                "ligand_abundance": obs["ligand_score"],
                "target_abundance": obs["receptor_score"],
            }

        rng = np.random.default_rng(seed)

        original_labels = df["cell_subclass"].values.copy()
        sender_mask = np.isin(original_labels, sender)
        receiver_mask = np.isin(original_labels, receiver)

        n_sender = len(sender)
        n_receiver = len(receiver)

        # Pre-compute all M permuted prob matrices on CPU, then batch the
        # comparison on GPU. This reduces M individual GPU transfers to one
        # batched transfer and a single vectorized comparison.
        perm_matrices = np.empty((M, n_sender, n_receiver), dtype=np.float64)

        # Reuse a single DataFrame copy across permutations (cal_prob_mtx
        # only reads df, never mutates it).
        df_j = df.copy()

        for j in range(M):
            labels_j = original_labels.copy()
            labels_j[sender_mask] = rng.permutation(original_labels[sender_mask])
            labels_j[receiver_mask] = rng.permutation(original_labels[receiver_mask])

            df_j["cell_subclass"] = labels_j

            perm_result = self._cpu.cal_prob_mtx(
                df_j, sender, receiver, lig_genes, lig_groups, lig_coeffs,
                rec_genes, rec_groups, rec_coeffs, method, K, mean_method,
            )
            perm_matrices[j] = perm_result["prob_mtx"]

        # Batched GPU comparison: (M, n_sender, n_receiver) > (1, n_sender, n_receiver)
        prob_mtx_gpu = torch.tensor(
            prob_mtx, dtype=torch.float64, device=self.device
        ).unsqueeze(0)
        perm_gpu = torch.tensor(
            perm_matrices, dtype=torch.float64, device=self.device
        )
        count_gpu = (perm_gpu > prob_mtx_gpu).to(torch.float64).sum(dim=0)

        # Move back to CPU
        pvalue = (count_gpu / M).cpu().numpy()
        net = bh_fdr_filter(prob_mtx, pvalue, fdr)

        return {
            "net": net,
            "pvalue": pvalue,
            "net0": prob_mtx,
            "FC": fc,
            "info": net.sum(),
            "ligand_abundance": obs["ligand_score"],
            "target_abundance": obs["receptor_score"],
        }
