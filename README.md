# NeuronChat (Python)

Python port of [NeuronChat](https://github.com/Wei-BioMath/NeuronChat) (Zhao et al., *Nat Commun*, 2023) — inference of neural-specific cell-cell communication from single-cell transcriptomics.

This port covers the core computational pipeline (`create_neuronchat`, `run_neuronchat`, `net_aggregation`, `update_interaction_db`). Visualization functions are not included.

## Installation

```bash
uv pip install -e .

# With GPU support (PyTorch/CUDA):
uv pip install -e ".[gpu]"

# With dev dependencies (pytest, pyreadr):
uv pip install -e ".[dev]"
```

Requires Python >= 3.12.

## Quick Start

```python
import anndata
from neuronchat import create_neuronchat, run_neuronchat, net_aggregation

# Load your single-cell data
adata = anndata.read_h5ad("your_data.h5ad")

# Create NeuronChat object (uses bundled mouse interaction database)
obj = create_neuronchat(adata, db="mouse", group_by="cell_type")

# Run communication inference with permutation testing
obj = run_neuronchat(obj, M=100, n_jobs=4)

# Aggregate networks across interaction pairs
agg = net_aggregation(obj.net, method="weight")

# GPU-accelerated (auto-detect all GPUs)
obj = run_neuronchat(obj, M=100, device="cuda")

# Explicit multi-GPU
obj = run_neuronchat(obj, M=100, device=["cuda:0", "cuda:1"])
```

## Architecture

```
src/neuronchat/
├── __init__.py              # Public API exports
├── core.py                  # NeuronChat and InteractionEntry dataclasses
├── create.py                # create_neuronchat, merge_neuronchat
├── run.py                   # run_neuronchat (joblib parallelism across interactions)
├── aggregation.py           # net_aggregation (5 methods)
├── database.py              # load_db, update_interaction_db
├── io.py                    # save_h5, load_h5, to_adata
├── _utils.py                # BH-FDR correction
├── data/
│   ├── interactionDB_mouse.json   # 183 interactions
│   └── interactionDB_human.json   # 190 interactions
└── backends/
    ├── __init__.py           # get_backend() factory
    ├── base.py               # ComputeBackend ABC
    ├── numpy_backend.py      # CPU: expression, probability, permutation test
    └── torch_backend.py      # GPU: per-permutation expr+prob on CUDA, multi-GPU
```

**Data flow:**

1. `create_neuronchat` — AnnData + interaction DB -> `NeuronChat` object (normalized signaling genes, cell group labels)
2. `run_neuronchat` — for each interaction, compute sender/receiver probability matrix via the selected backend, optionally run permutation test with BH-FDR filtering. Interactions are parallelized across CPU cores via joblib.
3. `net_aggregation` — collapse per-interaction network matrices into a single summary matrix

**Backend strategy pattern:** `run_neuronchat(device="cpu")` uses `NumpyBackend`; `device="cuda"` uses `TorchBackend` which runs grouped expression aggregation and probability matrix computation on GPU for each permutation. Multi-GPU is supported: `device="cuda"` auto-detects all GPUs, `device="cuda:0"` uses a single GPU, and `device=["cuda:0", "cuda:1"]` uses specific GPUs. Permutations are split evenly across GPUs via `ThreadPoolExecutor`.

## API Reference

### `create_neuronchat(adata, db="mouse", group_by="cell_type", layer=None, keep_data=True)`

Creates a `NeuronChat` object from an AnnData object.

- **adata** — `anndata.AnnData` with genes in `var_names` and cell groups in `obs`
- **db** — `"mouse"`, `"human"`, or a custom `dict` of `InteractionEntry` objects
- **group_by** — column in `adata.obs` for cell group labels
- **layer** — `None` for `adata.X`, or a key in `adata.layers`
- **keep_data** — store the full expression matrix (default `True`). Set to `False` to save memory on large datasets; only needed for `merge_neuronchat` with `merge_data=True`

### `run_neuronchat(obj, M=100, fdr=0.05, method=None, K=0.5, sender=None, receiver=None, strict=1, n_jobs=4, device="cpu", mean_method=None, seed=None)`

Runs communication inference for all interactions in the database.

- **M** — number of permutations (0 skips permutation testing)
- **fdr** — false discovery rate threshold for BH correction
- **method** — `None` (default stoichiometric), `"CellChat"`, or `"CellPhoneDB"`
- **sender/receiver** — subsets of cell groups (default: all groups)
- **n_jobs** — CPU parallelism across interactions (ignored when device is GPU)
- **device** — `"cpu"`, `"cuda"` (auto-detect all GPUs), `"cuda:N"` (single GPU), or `["cuda:0", "cuda:1"]` (explicit multi-GPU)
- **seed** — random seed for reproducible permutation tests

**Output fields** populated on the returned `NeuronChat` object:

| Field | Shape | Description |
|---|---|---|
| `net` | dict: name -> (n_sender, n_receiver) | Probability matrices filtered by BH-FDR |
| `net0` | dict: name -> (n_sender, n_receiver) | Unfiltered observed probability matrices |
| `pvalue` | dict: name -> (n_sender, n_receiver) | Permutation p-values |
| `fc` | (n_interactions,) | Fold-change per interaction |
| `info` | (n_interactions,) | Sum of each filtered net matrix |
| `ligand_abundance` | (n_groups, n_interactions) | Per-group ligand expression scores |
| `target_abundance` | (n_groups, n_interactions) | Per-group receptor expression scores |

### `net_aggregation(net, method="weight", cut_off=0.05)`

Aggregates per-interaction networks into a single summary matrix.

Methods: `"weight"`, `"count"`, `"weighted_count"`, `"weighted_count2"`, `"weight_threshold"`

### `update_interaction_db(db, name, lig_contributor, receptor_subunit, ...)`

Adds a custom interaction entry to the database.

### `merge_neuronchat(objects, names=None, merge_data=False, cell_prefix=False)`

Merges multiple `NeuronChat` objects for comparative analysis.

### Saving and Loading Results

```python
from neuronchat import save_h5, load_h5, to_adata

# Save to standalone HDF5 file (default)
save_h5(obj, "results/neuronchat_results.h5")

# Load back
results = load_h5("results/neuronchat_results.h5")
# results["net"], results["pvalue"], results["fc"], etc.

# Or write into an AnnData object (stored in adata.uns["neuronchat"])
to_adata(obj, adata)
adata.write("my_data.h5ad")  # results persist in .h5ad
```

- `save_h5(obj, path)` — saves results to a cross-platform HDF5 file (readable from R via `rhdf5`)
- `load_h5(path)` — loads results back as a dict of numpy arrays
- `to_adata(obj, adata)` — writes results into `adata.uns["neuronchat"]` for scanpy/AnnData integration

## Interaction Databases

Bundled databases for mouse (183 interactions) and human (190 interactions) are included as JSON. These were converted from the original R package `.rda` files using `scripts/convert_rda_to_json.py`.

## Dependencies

**Required:** numpy, scipy, pandas, anndata, h5py, joblib

**Optional:** torch (GPU backend)
