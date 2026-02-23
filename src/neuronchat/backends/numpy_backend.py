"""NumPy/CPU compute backend."""

from __future__ import annotations

import numpy as np

from neuronchat.backends.base import ComputeBackend


class NumpyBackend(ComputeBackend):
    """CPU compute backend using NumPy."""

    def cal_expr_by_group(self, df, gene_used, mean_method=None):
        if mean_method is not None and mean_method != "mean":
            raise ValueError(
                f"Unknown mean_method: '{mean_method}'. "
                "Supported values: None (quantile-weighted) or 'mean'."
            )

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
        gene_used = list(lig_genes) + list(rec_genes)
        expr_gene, cell_rownames = self.cal_expr_by_group(df, gene_used, mean_method)
        n_groups = len(cell_rownames)
        n_lig = len(lig_genes)

        if method is None:
            lig_expr = self._stoichiometric_expr(
                expr_gene[:, :n_lig], lig_groups, lig_coeffs, n_groups
            )
            rec_expr = self._stoichiometric_expr(
                expr_gene[:, n_lig:], rec_groups, rec_coeffs, n_groups
            )
            prob_mtx = lig_expr.reshape(-1, 1) @ rec_expr.reshape(1, -1)

        elif method == "CellChat":
            if n_lig > 1:
                lig_expr = np.exp(np.mean(np.log(expr_gene[:, :n_lig]), axis=1))
            else:
                lig_expr = expr_gene[:, 0]
            n_rec = len(rec_genes)
            if n_rec > 1:
                rec_expr = np.exp(np.mean(np.log(expr_gene[:, n_lig:]), axis=1))
            else:
                rec_expr = expr_gene[:, n_lig]

            def hill(x, k):
                return x ** 2 / (x ** 2 + k ** 2)

            prob_mtx = hill(lig_expr.reshape(-1, 1), K) @ hill(rec_expr.reshape(1, -1), K)

        elif method == "CellPhoneDB":
            if n_lig > 1:
                lig_expr = np.min(expr_gene[:, :n_lig], axis=1)
            else:
                lig_expr = expr_gene[:, 0]
            n_rec = len(rec_genes)
            if n_rec > 1:
                rec_expr = np.min(expr_gene[:, n_lig:], axis=1)
            else:
                rec_expr = expr_gene[:, n_lig]

            lig_bcast = lig_expr.reshape(-1, 1) @ np.ones((1, n_groups))
            rec_bcast = np.ones((n_groups, 1)) @ rec_expr.reshape(1, -1)
            prob_mtx = (lig_bcast + rec_bcast) / 2
            prob_mtx *= (lig_bcast > 0) * (rec_bcast > 0)
        else:
            raise ValueError(f"Unknown method: '{method}'")

        # Validate sender/receiver groups exist in data
        missing_senders = [s for s in sender if s not in cell_rownames]
        if missing_senders:
            raise ValueError(
                f"Sender groups not found in data: {missing_senders}. "
                f"Available groups: {cell_rownames}"
            )
        missing_receivers = [r for r in receiver if r not in cell_rownames]
        if missing_receivers:
            raise ValueError(
                f"Receiver groups not found in data: {missing_receivers}. "
                f"Available groups: {cell_rownames}"
            )

        # Sender/receiver subsetting
        sender_idx = [cell_rownames.index(s) for s in sender]
        receiver_idx = [cell_rownames.index(r) for r in receiver]
        prob_mtx_sub = prob_mtx[np.ix_(sender_idx, receiver_idx)]

        return {
            "prob_mtx": prob_mtx_sub,
            "ligand_score": lig_expr,
            "receptor_score": rec_expr,
        }

    @staticmethod
    def _stoichiometric_expr(
        gene_expr: np.ndarray,
        groups: list[int],
        coeffs: list[float],
        n_groups: int,
    ) -> np.ndarray:
        """Compute stoichiometric expression per cell group.

        Matches R logic in cal_prob_mtx_downstream lines 312-327:
        - R iterates i in 1:length(coeff), searching for group == i
        - For each group i, average expression of genes in that group
        - If no genes in group i, set to 1.0 (neutral in geometric mean)
        - Expand by coefficients: repeat each group column by its coeff
        - Geometric mean across expanded columns
        """
        groups_arr = np.array(groups)
        n_coeff = len(coeffs)

        # Step 1: per-group average — iterate over group IDs 1..n_coeff
        # (matching R's for(i in 1:length(coeff)) with which(group == i))
        group_expr = np.zeros((n_groups, n_coeff), dtype=np.float64)
        for i in range(n_coeff):
            group_id = i + 1  # R is 1-indexed
            gene_idx = np.where(groups_arr == group_id)[0]
            if len(gene_idx) == 0:
                group_expr[:, i] = 1.0
            elif len(gene_idx) == 1:
                group_expr[:, i] = gene_expr[:, gene_idx[0]]
            else:
                group_expr[:, i] = gene_expr[:, gene_idx].mean(axis=1)

        # Step 2: stoichiometric combination
        if n_coeff == 1 and coeffs[0] == 1:
            return group_expr[:, 0]

        # Expand: repeat columns by coefficients
        # R: rep(1:length(coeff), coeff) — repeat each column index by its coeff
        rep_coeff = []
        for i in range(n_coeff):
            rep_coeff.extend([i] * int(coeffs[i]))
        expanded = group_expr[:, rep_coeff]

        # Geometric mean across expanded columns
        result = np.exp(np.mean(np.log(expanded), axis=1))
        return result

    def permutation_test(self, df, sender, receiver, lig_genes, lig_groups,
                         lig_coeffs, rec_genes, rec_groups, rec_coeffs,
                         M=100, fdr=0.05, method=None, K=0.5,
                         mean_method=None, seed=None):
        from neuronchat._utils import bh_fdr_filter

        # Compute observed probability matrix
        obs = self.cal_prob_mtx(
            df, sender, receiver, lig_genes, lig_groups, lig_coeffs,
            rec_genes, rec_groups, rec_coeffs, method, K, mean_method,
        )
        prob_mtx = obs["prob_mtx"]

        # FC: max(range(lig), range(rec))
        fc_lig = obs["ligand_score"].max() - obs["ligand_score"].min()
        fc_rec = obs["receptor_score"].max() - obs["receptor_score"].min()
        fc = max(fc_lig, fc_rec)

        # Skip permutation if M=0 or all zeros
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

        n_sender = len(sender)
        n_receiver = len(receiver)
        count = np.zeros((n_sender, n_receiver), dtype=np.float64)
        early_stop_threshold = fdr * M

        # Precompute sender/receiver cell masks
        original_labels = df["cell_subclass"].values.copy()
        sender_mask = np.isin(original_labels, sender)
        receiver_mask = np.isin(original_labels, receiver)

        # Track which cell pairs are still "alive" (not early-stopped)
        alive = np.ones((n_sender, n_receiver), dtype=bool)

        # Reuse a single DataFrame copy across permutations to avoid M
        # DataFrame allocations. Only the cell_subclass column changes
        # between iterations; cal_prob_mtx only reads, never mutates df.
        df_j = df.copy()

        for j in range(M):
            labels_j = original_labels.copy()

            # Shuffle sender labels among sender cells (from original labels)
            labels_j[sender_mask] = rng.permutation(original_labels[sender_mask])

            # Shuffle receiver labels among receiver cells (from original labels)
            labels_j[receiver_mask] = rng.permutation(original_labels[receiver_mask])

            df_j["cell_subclass"] = labels_j

            perm_result = self.cal_prob_mtx(
                df_j, sender, receiver, lig_genes, lig_groups, lig_coeffs,
                rec_genes, rec_groups, rec_coeffs, method, K, mean_method,
            )
            exceeds = (perm_result["prob_mtx"] > prob_mtx).astype(np.float64)
            count += exceeds * alive

            # Sequential rejection: mark pairs where count > fdr * M.
            # Once count exceeds fdr * M, the p-value (count/M) is > fdr,
            # which is guaranteed to fail BH correction (max BH threshold
            # is fdr). The net result is identical to R; however, reported
            # p-values for non-significant entries will be underestimates
            # since we stop counting early.
            alive &= count <= early_stop_threshold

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
