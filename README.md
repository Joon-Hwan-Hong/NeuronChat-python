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
```

## API Reference

### `create_neuronchat(adata, db="mouse", group_by="cell_type", layer=None)`

Creates a `NeuronChat` object from an AnnData object.

- **adata** — `anndata.AnnData` with genes in `var_names` and cell groups in `obs`
- **db** — `"mouse"`, `"human"`, or a custom `dict` of `InteractionEntry` objects
- **group_by** — column in `adata.obs` for cell group labels
- **layer** — `None` for `adata.X`, or a key in `adata.layers`

### `run_neuronchat(obj, M=100, fdr=0.05, method=None, K=0.5, sender=None, receiver=None, strict=1, n_jobs=4, device="cpu", mean_method=None)`

Runs communication inference for all interactions in the database.

- **M** — number of permutations (0 skips permutation testing)
- **fdr** — false discovery rate threshold for BH correction
- **method** — `None` (default stoichiometric), `"CellChat"`, or `"CellPhoneDB"`
- **sender/receiver** — subsets of cell groups (default: all groups)
- **n_jobs** — CPU parallelism across interactions (ignored when `device="cuda"`)
- **device** — `"cpu"` or `"cuda"` for GPU-accelerated permutation testing

### `net_aggregation(net, method="weight", cut_off=0.05)`

Aggregates per-interaction networks into a single summary matrix.

Methods: `"weight"`, `"count"`, `"weighted_count"`, `"weighted_count2"`, `"weight_threshold"`

### `update_interaction_db(db, name, lig_contributor, receptor_subunit, ...)`

Adds a custom interaction entry to the database.

### `merge_neuronchat(objects, names=None, merge_data=False, cell_prefix=False)`

Merges multiple `NeuronChat` objects for comparative analysis.

## Interaction Databases

Bundled databases for mouse (183 interactions) and human (190 interactions) are included as JSON. These were converted from the original R package `.rda` files using `scripts/convert_rda_to_json.py`.

## Dependencies

**Required:** numpy, scipy, pandas, anndata, joblib

**Optional:** torch (GPU backend)
