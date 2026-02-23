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
    keep_data: bool = True,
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
    keep_data : bool
        Whether to store the full expression matrix. Only needed for
        merge_neuronchat with merge_data=True. Set to False to save
        memory on large datasets.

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

    # Get gene indices (O(1) lookup via dict instead of O(n) list.index)
    var_name_to_idx = {name: i for i, name in enumerate(adata.var_names)}
    gene_idx = [var_name_to_idx[g] for g in signaling_genes_sorted]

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

    # Store full data matrix (only if requested)
    if keep_data:
        if scipy.sparse.issparse(data_matrix):
            data = data_matrix.copy()
        else:
            data = np.array(data_matrix, dtype=np.float64)
    else:
        data = None

    return NeuronChat(
        data=data,
        data_signaling=data_signaling,
        meta=adata.obs.copy(),
        idents=idents,
        db=interaction_db,
        lr=list(interaction_db.keys()),
        mode="single",
    )


def merge_neuronchat(
    objects: list[NeuronChat],
    names: list[str] | None = None,
    merge_data: bool = False,
    cell_prefix: bool = False,
) -> NeuronChat:
    """Merge multiple NeuronChat objects.

    Parameters
    ----------
    objects : list[NeuronChat]
        List of NeuronChat objects (must have run_neuronchat completed).
    names : list[str] | None
        Dataset names. Defaults to Dataset_1, Dataset_2, etc.
    merge_data : bool
        Whether to merge the full data matrix (not just signaling data).
    cell_prefix : bool
        Whether to prefix cell names with dataset name to avoid collisions.

    Returns
    -------
    Merged NeuronChat object with mode='merged'.
    """
    if names is None:
        names = [f"Dataset_{i + 1}" for i in range(len(objects))]

    if len(names) != len(objects):
        raise ValueError("Length of names must match length of objects")

    # Handle cell name collisions.
    # NOTE: cell_prefix=True mutates the input objects' data_signaling index,
    # faithful to R's mergeNeuronChat which also mutates input objects in-place.
    if cell_prefix:
        for i, (obj, name) in enumerate(zip(objects, names)):
            new_index = [f"{c}_{name}" for c in obj.data_signaling.index]
            obj.data_signaling = obj.data_signaling.copy()
            obj.data_signaling.index = new_index
    else:
        all_cells: list[str] = []
        for obj in objects:
            all_cells.extend(obj.data_signaling.index.tolist())
        if len(all_cells) != len(set(all_cells)):
            raise ValueError(
                "Duplicate cell names detected across datasets. "
                "Set cell_prefix=True to avoid this."
            )

    # Merge net and idents
    net_merged = {name: obj.net for name, obj in zip(names, objects)}
    idents_merged = {name: obj.idents for name, obj in zip(names, objects)}

    # Merge metadata
    meta_cols = set(objects[0].meta.columns)
    for obj in objects[1:]:
        meta_cols &= set(obj.meta.columns)

    meta_joint = pd.concat(
        [obj.meta[list(meta_cols)] for obj in objects],
        axis=0,
    )
    dataset_labels = []
    for obj, name in zip(objects, names):
        dataset_labels.extend([name] * len(obj.meta))
    meta_joint["datasets"] = pd.Categorical(dataset_labels, categories=names)

    # Merge signaling data — use intersection of gene columns across objects.
    # NOTE: R's mergeNeuronChat takes the UNION of signaling genes and re-derives
    # data.signaling.joint from the merged raw @data matrix. We use intersection
    # because the Python port stores pre-normalized data_signaling and does not
    # re-derive from raw data. In practice, objects from the same species/DB
    # have identical gene sets, so the result is equivalent.
    gene_cols_sets = [
        set(obj.data_signaling.columns) - {"cell_subclass"}
        for obj in objects
    ]
    common_gene_cols = sorted(
        gene_cols_sets[0].intersection(*gene_cols_sets[1:])
    )
    data_sig_joint = pd.concat(
        [obj.data_signaling[common_gene_cols + ["cell_subclass"]] for obj in objects],
        axis=0,
    )

    # Joint idents
    idents_list = []
    idents_levels = []
    for obj in objects:
        idents_list.extend(obj.idents.tolist())
        for level in obj.idents.categories:
            if level not in idents_levels:
                idents_levels.append(level)
    idents_joint = pd.Categorical(idents_list, categories=idents_levels)
    idents_merged["joint"] = idents_joint

    # Data matrix
    if merge_data:
        # Merge full data matrices (cells x genes) across objects.
        # R uses rowname-based intersection; Python requires matching gene dimension
        # since NeuronChat.data doesn't carry gene names.
        missing = [i for i, obj in enumerate(objects) if obj.data is None]
        if missing:
            raise ValueError(
                f"merge_data=True but objects at indices {missing} have no "
                "data matrix (created with keep_data=False). Recreate them "
                "with keep_data=True to use merge_data=True."
            )
        gene_dims = set()
        for obj in objects:
            if scipy.sparse.issparse(obj.data):
                gene_dims.add(obj.data.shape[1])
            elif obj.data.ndim == 2:
                gene_dims.add(obj.data.shape[1])
            else:
                gene_dims.add(obj.data.shape[0])
        if len(gene_dims) != 1:
            raise ValueError(
                f"Cannot merge full data matrices: gene dimensions differ "
                f"{sorted(gene_dims)}. All objects must have the same genes "
                "when merge_data=True."
            )
        if scipy.sparse.issparse(objects[0].data):
            data_joint = scipy.sparse.vstack([obj.data for obj in objects])
        else:
            data_joint = np.vstack([obj.data for obj in objects])
    else:
        # When merge_data=False, R omits the data slot entirely. We store
        # transposed signaling data as a minimal stand-in (genes x cells).
        data_joint = data_sig_joint.drop(columns=["cell_subclass"]).values.T

    return NeuronChat(
        data=data_joint,
        data_signaling=data_sig_joint,
        meta=meta_joint,
        idents=idents_merged,
        db=objects[0].db,
        lr=objects[0].lr,
        net=net_merged,
        mode="merged",
    )
