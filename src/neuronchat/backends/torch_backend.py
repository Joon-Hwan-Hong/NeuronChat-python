"""PyTorch/GPU compute backend."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from neuronchat._utils import bh_fdr_filter
from neuronchat.backends.base import ComputeBackend


class TorchBackend(ComputeBackend):
    """GPU compute backend using PyTorch.

    Moves grouped expression aggregation and probability matrix computation
    to GPU for each permutation.  Supports multi-GPU by splitting M
    permutations across devices via ThreadPoolExecutor.

    Device specification:
    - ``"cuda"``  — auto-detect all available GPUs
    - ``"cuda:0"`` — single specific GPU
    - ``["cuda:0", "cuda:1"]`` — explicit multi-GPU

    The observed probability matrix is always computed on CPU (via
    NumpyBackend) so that M=0 results are bit-identical to the CPU backend.
    Permuted matrices are computed on GPU; floating-point results may differ
    slightly from CPU (different order of operations in quantile, etc.).
    """

    def __init__(self, device: str | list[str] = "cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. Install PyTorch with CUDA support "
                "or use device='cpu'."
            )
        if isinstance(device, list):
            self.devices = [torch.device(d) for d in device]
        elif device == "cuda":
            n_gpus = torch.cuda.device_count()
            self.devices = [torch.device(f"cuda:{i}") for i in range(n_gpus)]
        else:
            self.devices = [torch.device(device)]

        self.device = self.devices[0]

        from neuronchat.backends.numpy_backend import NumpyBackend
        self._cpu = NumpyBackend()

    # ------------------------------------------------------------------
    # Public API — delegate to CPU for single-shot computations
    # ------------------------------------------------------------------

    def cal_expr_by_group(self, df, gene_used, mean_method=None):
        return self._cpu.cal_expr_by_group(df, gene_used, mean_method)

    def cal_prob_mtx(self, df, sender, receiver, lig_genes, lig_groups,
                     lig_coeffs, rec_genes, rec_groups, rec_coeffs,
                     method=None, K=0.5, mean_method=None):
        return self._cpu.cal_prob_mtx(
            df, sender, receiver, lig_genes, lig_groups, lig_coeffs,
            rec_genes, rec_groups, rec_coeffs, method, K, mean_method,
        )

    # ------------------------------------------------------------------
    # GPU helper kernels (static — used by _permutation_chunk workers)
    # ------------------------------------------------------------------

    @staticmethod
    def _gpu_grouped_expr(data_t, labels_t, n_groups, mean_method):
        """Compute per-group expression on GPU.

        Parameters
        ----------
        data_t : Tensor (n_cells, n_genes) float64 on GPU
        labels_t : Tensor (n_cells,) int64 on GPU, 0-indexed group codes
        n_groups : int
        mean_method : str | None

        Returns
        -------
        Tensor (n_groups, n_genes) float64 on GPU
        """
        n_genes = data_t.shape[1]
        result = torch.empty(
            (n_groups, n_genes), dtype=torch.float64, device=data_t.device
        )
        for i in range(n_groups):
            mask = labels_t == i
            group_data = data_t[mask]
            if mean_method == "mean":
                result[i] = group_data.mean(dim=0)
            else:
                q1 = torch.quantile(group_data, 0.25, dim=0, interpolation="linear")
                q2 = torch.quantile(group_data, 0.50, dim=0, interpolation="linear")
                q3 = torch.quantile(group_data, 0.75, dim=0, interpolation="linear")
                result[i] = 0.25 * q1 + 0.5 * q2 + 0.25 * q3
        return result

    @staticmethod
    def _gpu_stoichiometric_expr(gene_expr, groups, coeffs, n_groups):
        """GPU port of NumpyBackend._stoichiometric_expr.

        Parameters
        ----------
        gene_expr : Tensor (n_groups, n_component_genes) on GPU
        groups : list[int] — 1-indexed group IDs parallel to genes
        coeffs : list[float] — stoichiometric coefficients per group
        n_groups : int

        Returns
        -------
        Tensor (n_groups,) on GPU
        """
        device = gene_expr.device
        groups_t = torch.tensor(groups, dtype=torch.int64, device=device)
        n_coeff = len(coeffs)

        group_expr = torch.zeros(
            (n_groups, n_coeff), dtype=torch.float64, device=device
        )
        for i in range(n_coeff):
            group_id = i + 1  # R is 1-indexed
            gene_idx = (groups_t == group_id).nonzero(as_tuple=True)[0]
            if len(gene_idx) == 0:
                group_expr[:, i] = 1.0
            elif len(gene_idx) == 1:
                group_expr[:, i] = gene_expr[:, gene_idx[0]]
            else:
                group_expr[:, i] = gene_expr[:, gene_idx].mean(dim=1)

        if n_coeff == 1 and coeffs[0] == 1:
            return group_expr[:, 0]

        rep_coeff = []
        for i in range(n_coeff):
            rep_coeff.extend([i] * int(coeffs[i]))
        expanded = group_expr[:, rep_coeff]

        return torch.exp(torch.mean(torch.log(expanded), dim=1))

    @staticmethod
    def _gpu_prob_mtx(expr_gene, n_lig, sender_idx, receiver_idx,
                      lig_groups, lig_coeffs, rec_groups, rec_coeffs,
                      method, K):
        """Compute probability matrix on GPU.

        Parameters
        ----------
        expr_gene : Tensor (n_groups, n_genes) on GPU
        n_lig : int
        sender_idx, receiver_idx : list[int]
        lig_groups, lig_coeffs, rec_groups, rec_coeffs : interaction params
        method : str | None
        K : float

        Returns
        -------
        (prob_mtx_sub, lig_expr, rec_expr) — tensors on GPU
        """
        n_groups = expr_gene.shape[0]

        if method is None:
            lig_expr = TorchBackend._gpu_stoichiometric_expr(
                expr_gene[:, :n_lig], lig_groups, lig_coeffs, n_groups
            )
            rec_expr = TorchBackend._gpu_stoichiometric_expr(
                expr_gene[:, n_lig:], rec_groups, rec_coeffs, n_groups
            )
            prob_mtx = lig_expr.unsqueeze(1) * rec_expr.unsqueeze(0)

        elif method == "CellChat":
            if n_lig > 1:
                lig_expr = torch.exp(
                    torch.mean(torch.log(expr_gene[:, :n_lig]), dim=1)
                )
            else:
                lig_expr = expr_gene[:, 0]
            n_rec = expr_gene.shape[1] - n_lig
            if n_rec > 1:
                rec_expr = torch.exp(
                    torch.mean(torch.log(expr_gene[:, n_lig:]), dim=1)
                )
            else:
                rec_expr = expr_gene[:, n_lig]

            lig_hill = lig_expr ** 2 / (lig_expr ** 2 + K ** 2)
            rec_hill = rec_expr ** 2 / (rec_expr ** 2 + K ** 2)
            prob_mtx = lig_hill.unsqueeze(1) * rec_hill.unsqueeze(0)

        elif method == "CellPhoneDB":
            if n_lig > 1:
                lig_expr = torch.min(expr_gene[:, :n_lig], dim=1).values
            else:
                lig_expr = expr_gene[:, 0]
            n_rec = expr_gene.shape[1] - n_lig
            if n_rec > 1:
                rec_expr = torch.min(expr_gene[:, n_lig:], dim=1).values
            else:
                rec_expr = expr_gene[:, n_lig]

            lig_bcast = lig_expr.unsqueeze(1).expand(-1, n_groups)
            rec_bcast = rec_expr.unsqueeze(0).expand(n_groups, -1)
            prob_mtx = (lig_bcast + rec_bcast) / 2
            prob_mtx = prob_mtx * (lig_bcast > 0) * (rec_bcast > 0)

        else:
            raise ValueError(f"Unknown method: '{method}'")

        prob_mtx_sub = prob_mtx[sender_idx][:, receiver_idx]
        return prob_mtx_sub, lig_expr, rec_expr

    # ------------------------------------------------------------------
    # Permutation worker (one per GPU)
    # ------------------------------------------------------------------

    @staticmethod
    def _permutation_chunk(device, data_np, label_codes_np,
                           sender_mask, receiver_mask,
                           sender_idx, receiver_idx,
                           n_groups, n_lig,
                           lig_groups, lig_coeffs,
                           rec_groups, rec_coeffs,
                           method, K, mean_method,
                           M_chunk, rng, obs_prob_np):
        """Run *M_chunk* permutations on a specific GPU.

        Label permutation uses numpy RNG on CPU for cross-device seed
        reproducibility; expression aggregation and probability computation
        run on GPU.

        Returns
        -------
        count : ndarray (n_sender, n_receiver)
            Number of times permuted prob > observed prob.
        """
        dev = torch.device(device)
        data_t = torch.tensor(data_np, dtype=torch.float64, device=dev)
        obs_t = torch.tensor(obs_prob_np, dtype=torch.float64, device=dev)

        n_sender = len(sender_idx)
        n_receiver = len(receiver_idx)
        count_t = torch.zeros(
            (n_sender, n_receiver), dtype=torch.float64, device=dev
        )

        for _j in range(M_chunk):
            labels_j = label_codes_np.copy()
            labels_j[sender_mask] = rng.permutation(
                label_codes_np[sender_mask]
            )
            labels_j[receiver_mask] = rng.permutation(
                label_codes_np[receiver_mask]
            )

            labels_t = torch.tensor(labels_j, dtype=torch.int64, device=dev)

            expr_gene = TorchBackend._gpu_grouped_expr(
                data_t, labels_t, n_groups, mean_method
            )
            prob_sub, _, _ = TorchBackend._gpu_prob_mtx(
                expr_gene, n_lig, sender_idx, receiver_idx,
                lig_groups, lig_coeffs, rec_groups, rec_coeffs,
                method, K,
            )

            count_t += (prob_sub > obs_t).to(torch.float64)

        return count_t.cpu().numpy()

    # ------------------------------------------------------------------
    # Permutation test — main entry point
    # ------------------------------------------------------------------

    def permutation_test(self, df, sender, receiver, lig_genes, lig_groups,
                         lig_coeffs, rec_genes, rec_groups, rec_coeffs,
                         M=100, fdr=0.05, method=None, K=0.5,
                         mean_method=None, seed=None):
        # Compute observed on CPU for exact numpy compatibility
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

        # -- Preprocess DataFrame to numpy arrays for GPU transfer ----------

        gene_used = list(lig_genes) + list(rec_genes)
        groups_sorted = sorted(df["cell_subclass"].unique())
        n_groups = len(groups_sorted)
        group_to_code = {g: i for i, g in enumerate(groups_sorted)}

        data_np = df[gene_used].values.astype(np.float64)
        original_labels = df["cell_subclass"].values
        label_codes_np = np.array(
            [group_to_code[lbl] for lbl in original_labels], dtype=np.int64
        )

        sender_codes = np.array(
            [group_to_code[s] for s in sender], dtype=np.int64
        )
        receiver_codes = np.array(
            [group_to_code[r] for r in receiver], dtype=np.int64
        )
        sender_mask = np.isin(label_codes_np, sender_codes)
        receiver_mask = np.isin(label_codes_np, receiver_codes)

        sender_idx = [group_to_code[s] for s in sender]
        receiver_idx = [group_to_code[r] for r in receiver]
        n_lig = len(lig_genes)

        # -- Dispatch permutations ------------------------------------------

        n_devices = len(self.devices)
        base_rng = np.random.default_rng(seed)

        if n_devices == 1:
            count = self._permutation_chunk(
                str(self.devices[0]), data_np, label_codes_np,
                sender_mask, receiver_mask,
                sender_idx, receiver_idx,
                n_groups, n_lig,
                lig_groups, lig_coeffs,
                rec_groups, rec_coeffs,
                method, K, mean_method,
                M, base_rng, prob_mtx,
            )
        else:
            # Split M permutations across GPUs
            child_rngs = base_rng.spawn(n_devices)
            base_chunk = M // n_devices
            remainder = M % n_devices
            chunks = [
                base_chunk + (1 if i < remainder else 0)
                for i in range(n_devices)
            ]

            with ThreadPoolExecutor(max_workers=n_devices) as pool:
                futures = []
                for i, dev in enumerate(self.devices):
                    if chunks[i] == 0:
                        continue
                    futures.append(pool.submit(
                        TorchBackend._permutation_chunk,
                        str(dev), data_np, label_codes_np,
                        sender_mask, receiver_mask,
                        sender_idx, receiver_idx,
                        n_groups, n_lig,
                        lig_groups, lig_coeffs,
                        rec_groups, rec_coeffs,
                        method, K, mean_method,
                        chunks[i], child_rngs[i], prob_mtx,
                    ))

                count = np.zeros_like(prob_mtx)
                for f in futures:
                    count += f.result()

        pvalue = count / M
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
