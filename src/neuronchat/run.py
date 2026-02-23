"""NeuronChat main analysis runner."""

from __future__ import annotations

import copy

import numpy as np
from joblib import Parallel, delayed

from neuronchat.backends import get_backend
from neuronchat.core import NeuronChat


def _process_interaction(
    backend,
    data_signaling,
    sender,
    receiver,
    entry,
    available_genes,
    strict,
    M,
    fdr,
    K,
    method,
    mean_method,
    seed,
):
    """Process a single interaction pair. Called in parallel."""
    lig_genes = entry.lig_contributor
    rec_genes = entry.receptor_subunit
    lig_groups = entry.lig_contributor_group
    rec_groups = entry.receptor_subunit_group
    lig_coeffs = entry.lig_contributor_coeff
    rec_coeffs = entry.receptor_subunit_coeff

    # Filter genes to those present
    lig_mask = [g in available_genes for g in lig_genes]
    rec_mask = [g in available_genes for g in rec_genes]
    lig_genes_filt = [g for g, m in zip(lig_genes, lig_mask) if m]
    rec_genes_filt = [g for g, m in zip(rec_genes, rec_mask) if m]
    lig_groups_filt = [g for g, m in zip(lig_groups, lig_mask) if m]
    rec_groups_filt = [g for g, m in zip(rec_groups, rec_mask) if m]

    # Check gene group availability
    lig_present_groups = set(lig_groups_filt)
    rec_present_groups = set(rec_groups_filt)
    all_lig_groups = set(entry.lig_contributor_group)
    all_rec_groups = set(entry.receptor_subunit_group)

    if strict == 1:
        lig_ok = all_lig_groups == (all_lig_groups & lig_present_groups)
        rec_ok = all_rec_groups == (all_rec_groups & rec_present_groups)
    else:
        lig_ok = len(lig_present_groups) > 0
        rec_ok = len(rec_present_groups) > 0

    n_sender = len(sender)
    n_receiver = len(receiver)

    if not (lig_ok and rec_ok):
        zero_net = np.zeros((n_sender, n_receiver), dtype=np.float64)
        return {
            "net": zero_net,
            "pvalue": zero_net.copy(),
            "net0": zero_net.copy(),
            "FC": 0.0,
            "info": 0.0,
            "ligand_abundance": np.zeros(0),
            "target_abundance": np.zeros(0),
        }

    return backend.permutation_test(
        data_signaling,
        sender,
        receiver,
        lig_genes_filt,
        lig_groups_filt,
        lig_coeffs,
        rec_genes_filt,
        rec_groups_filt,
        rec_coeffs,
        M,
        fdr,
        method,
        K,
        mean_method,
        seed,
    )


def run_neuronchat(
    obj: NeuronChat,
    sender: list[str] | None = None,
    receiver: list[str] | None = None,
    M: int = 100,
    fdr: float = 0.05,
    K: float = 0.5,
    method: str | None = None,
    mean_method: str | None = None,
    strict: int = 1,
    n_jobs: int = 4,
    device: str | list[str] = "cpu",
    seed: int | None = None,
) -> NeuronChat:
    """Run NeuronChat communication analysis.

    Parameters
    ----------
    obj : NeuronChat
        Object created by create_neuronchat.
    sender, receiver : list[str] | None
        Cell groups. None means all groups.
    M : int
        Number of permutations. 0 skips permutation test.
    fdr : float
        FDR cutoff for BH correction.
    K : float
        Hill coefficient for CellChat method.
    method : str | None
        None (default), 'CellChat', or 'CellPhoneDB'.
    mean_method : str | None
        None (quantile-weighted) or 'mean'.
    strict : int
        1: require all gene groups present. 0: require any.
    n_jobs : int
        Number of parallel workers (CPU backend only).
    device : str | list[str]
        ``'cpu'`` for NumPy backend, ``'cuda'`` (auto-detect all GPUs),
        ``'cuda:N'`` (single GPU), or ``['cuda:0', 'cuda:1']``
        (explicit multi-GPU) for PyTorch GPU backend.
    seed : int | None
        Random seed for reproducible permutation tests. Each interaction
        receives a deterministic per-interaction seed derived from this
        value (seed + interaction_index) to ensure reproducibility with
        parallel execution. None uses non-deterministic randomness.

    Returns
    -------
    NeuronChat object with net, net0, pvalue, fc, info,
    ligand_abundance, target_abundance populated.
    """
    backend = get_backend(device)

    # Default sender/receiver: all groups
    all_groups = sorted(obj.data_signaling["cell_subclass"].unique())
    if sender is None:
        sender = all_groups
    if receiver is None:
        receiver = all_groups

    available_genes = set(
        c for c in obj.data_signaling.columns if c != "cell_subclass"
    )

    interaction_names = list(obj.db.keys())
    entries = list(obj.db.values())

    # Determine parallelism
    effective_jobs = n_jobs if (isinstance(device, str) and device == "cpu") else 1

    # Derive per-interaction seeds for reproducibility with parallel execution.
    # Each interaction gets seed + i so results are deterministic regardless
    # of joblib worker assignment order.
    interaction_seeds = (
        [seed + i for i in range(len(entries))] if seed is not None else
        [None] * len(entries)
    )

    results = Parallel(n_jobs=effective_jobs)(
        delayed(_process_interaction)(
            backend,
            obj.data_signaling,
            sender,
            receiver,
            entry,
            available_genes,
            strict,
            M,
            fdr,
            K,
            method,
            mean_method,
            i_seed,
        )
        for entry, i_seed in zip(entries, interaction_seeds)
    )

    # Collect results
    n_groups = len(all_groups)
    n_interactions = len(interaction_names)

    net = {}
    net0 = {}
    pvalue = {}
    fc_all = np.zeros(n_interactions, dtype=np.float64)
    info_all = np.zeros(n_interactions, dtype=np.float64)
    lig_abundance = np.zeros((n_groups, n_interactions), dtype=np.float64)
    tar_abundance = np.zeros((n_groups, n_interactions), dtype=np.float64)

    for j, (name, res) in enumerate(zip(interaction_names, results)):
        net[name] = res["net"]
        net0[name] = res["net0"]
        pvalue[name] = res["pvalue"]
        fc_all[j] = res["FC"]
        info_all[j] = res["info"]
        if len(res["ligand_abundance"]) > 0:
            lig_abundance[:, j] = res["ligand_abundance"]
            tar_abundance[:, j] = res["target_abundance"]

    # Return new object with results
    result = copy.copy(obj)
    result.net = net
    result.net0 = net0
    result.pvalue = pvalue
    result.fc = fc_all
    result.info = info_all
    result.ligand_abundance = lig_abundance
    result.target_abundance = tar_abundance

    return result
