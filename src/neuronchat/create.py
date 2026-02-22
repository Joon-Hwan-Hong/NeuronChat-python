"""NeuronChat object creation and merging."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse

import anndata

from neuronchat.core import InteractionEntry, NeuronChat
from neuronchat.database import load_db


def create_neuronchat(
    adata: anndata.AnnData,
    db: str | dict[str, InteractionEntry] = "mouse",
    group_by: str = "cell_type",
    layer: str | None = None,
) -> NeuronChat:
    """Create a NeuronChat object from an AnnData object.

    Parameters
    ----------
    adata : anndata.AnnData
        Annotated data matrix with normalized (not raw count) expression.
    db : str or dict
        'mouse', 'human', or a custom dict of InteractionEntry.
    group_by : str
        Column name in adata.obs for cell group labels.
    layer : str | None
        Layer to use. None uses adata.X.

    Returns
    -------
    NeuronChat object ready for run_neuronchat().
    """
    # Load interaction DB
    if isinstance(db, str):
        interaction_db = load_db(db)
    else:
        interaction_db = dict(db)

    # De-duplicate and sort by name
    interaction_db = {
        k: interaction_db[k] for k in sorted(interaction_db.keys())
    }

    # Collect all signaling genes
    signaling_genes: set[str] = set()
    for entry in interaction_db.values():
        signaling_genes.update(entry.lig_contributor)
        signaling_genes.update(entry.receptor_subunit)

    # Filter to genes present in data
    available_genes = set(adata.var_names)
    signaling_genes_sorted = sorted(signaling_genes & available_genes)

    # Extract expression matrix
    if layer is not None:
        data_matrix = adata.layers[layer]
    else:
        data_matrix = adata.X

    # Get gene indices
    var_names_list = list(adata.var_names)
    gene_idx = [var_names_list.index(g) for g in signaling_genes_sorted]

    if scipy.sparse.issparse(data_matrix):
        sig_values = data_matrix[:, gene_idx].toarray()
    else:
        sig_values = np.array(data_matrix[:, gene_idx], dtype=np.float64)

    sig_values = sig_values.astype(np.float64)

    # Normalize to [0, 1]
    max_val = sig_values.max()
    if max_val > 0:
        sig_values = sig_values / max_val

    # Build data_signaling DataFrame (cells x genes)
    data_signaling = pd.DataFrame(
        sig_values,
        columns=signaling_genes_sorted,
        index=adata.obs_names,
    )
    data_signaling["cell_subclass"] = adata.obs[group_by].values

    # Group labels
    group_labels = adata.obs[group_by].values
    idents = pd.Categorical(group_labels)

    # Store full data matrix
    if scipy.sparse.issparse(data_matrix):
        data = data_matrix.copy()
    else:
        data = np.array(data_matrix, dtype=np.float64)

    return NeuronChat(
        data=data,
        data_signaling=data_signaling,
        meta=adata.obs.copy(),
        idents=idents,
        db=interaction_db,
        lr=list(interaction_db.keys()),
        mode="single",
    )
