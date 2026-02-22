# NeuronChat Python Port — Design Document

**Date**: 2026-02-22
**Source**: R package NeuronChat v1.0.0 (Zhao et al.)
**Scope**: Python port of `createNeuronChat`, `run_NeuronChat`, `net_aggregation`, `update_interactionDB` and supporting functions. Visualization is excluded.

---

## 1. Package Structure

```
src/neuronchat/
├── __init__.py              # Public API exports
├── core.py                  # NeuronChat and InteractionEntry dataclasses
├── create.py                # create_neuronchat(), merge_neuronchat()
├── run.py                   # run_neuronchat() — orchestration + parallelism
├── aggregation.py           # net_aggregation() — 5 methods
├── database.py              # load_db(), update_interaction_db()
├── backends/
│   ├── __init__.py          # get_backend() factory
│   ├── base.py              # ComputeBackend ABC
│   ├── numpy_backend.py     # NumPy/CPU implementation
│   └── torch_backend.py     # PyTorch/GPU implementation
├── data/
│   ├── interactionDB_mouse.json
│   └── interactionDB_human.json
└── _utils.py                # BH-FDR correction, shared helpers
```

Installable as a proper Python package via `pip install -e .` with `pyproject.toml` and src layout.

---

## 2. Core Data Model

### NeuronChat dataclass (`core.py`)

```python
@dataclass
class NeuronChat:
    data: np.ndarray | scipy.sparse.spmatrix     # Normalized expression (genes x cells)
    data_signaling: pd.DataFrame                  # Signaling genes (cells x genes) + cell_subclass col
    meta: pd.DataFrame                            # Cell metadata
    idents: pd.Categorical                        # Cell group labels
    db: dict[str, InteractionEntry]               # Interaction database
    lr: list[str]                                 # Interaction pair names

    # Populated by run_neuronchat:
    net: dict[str, np.ndarray] | None = None      # Filtered prob matrices per interaction
    net0: dict[str, np.ndarray] | None = None     # Unfiltered prob matrices
    pvalue: dict[str, np.ndarray] | None = None   # P-value matrices
    fc: np.ndarray | None = None                  # Fold change per interaction
    info: np.ndarray | None = None                # Information flow per interaction
    ligand_abundance: np.ndarray | None = None    # (n_groups x n_interactions)
    target_abundance: np.ndarray | None = None    # (n_groups x n_interactions)

    mode: str = "single"                          # "single" or "merged"
```

### InteractionEntry dataclass (`core.py`)

```python
@dataclass
class InteractionEntry:
    lig_contributor: list[str]
    receptor_subunit: list[str]
    lig_contributor_group: list[int]
    lig_contributor_coeff: list[float]
    receptor_subunit_group: list[int]
    receptor_subunit_coeff: list[float]
    interaction_type: str
    ligand_type: str
```

---

## 3. Backend Abstraction

### Abstract base (`backends/base.py`)

```python
class ComputeBackend(ABC):
    @abstractmethod
    def cal_expr_by_group(self, df, gene_used, group_col, mean_method) -> np.ndarray:
        """Per-group expression. Returns (n_groups x n_genes) array."""
        ...

    @abstractmethod
    def cal_prob_mtx(self, expr_gene, n_groups, lig_indices, lig_groups, lig_coeffs,
                     rec_indices, rec_groups, rec_coeffs, method, K) -> dict:
        """Communication probability matrix for one interaction pair."""
        ...

    @abstractmethod
    def permutation_test(self, df, sender, receiver, lig_args, rec_args,
                         M, fdr, method, K, mean_method) -> dict:
        """Permutation test for one interaction.
        Returns dict with keys: net, pvalue, net0, FC, info,
                                ligand_abundance, target_abundance."""
        ...
```

### Backend factory (`backends/__init__.py`)

```python
def get_backend(device: str = "cpu") -> ComputeBackend:
    if device == "cpu":
        from .numpy_backend import NumpyBackend
        return NumpyBackend()
    elif device.startswith("cuda"):
        from .torch_backend import TorchBackend
        return TorchBackend(device=device)
    else:
        raise ValueError(f"Unknown device: {device}")
```

Both backends produce identical float64 results. They differ only in the engine used for the inner permutation loop.

---

## 4. Core Algorithms — Faithful R Translation

All mathematical procedures below match the R implementation exactly. No substitutions, approximations, or numerical safeguards are added.

### 4.1 `cal_expr_by_group`

Two modes:

**Default (quantile-weighted)**:
For each group, for each gene:
- Q1 = `quantile(values, 0.25)` using linear interpolation (R type=7 = NumPy `method='linear'`)
- Q2 = `quantile(values, 0.50)` same interpolation
- Q3 = `quantile(values, 0.75)` same interpolation
- Result = `0.25 * Q1 + 0.50 * Q2 + 0.25 * Q3`

**`mean_method='mean'`**: Simple arithmetic mean per group per gene.

Row order: sorted unique group labels (matching R's `keyby` which sorts by key).

Returns: `(n_groups x n_genes)` float64 array.

### 4.2 `cal_prob_mtx` — Three methods

**Default method (`method=None`)**:

For ligand expression:
1. For each stoichiometric group `i`, compute per-cell-group expression:
   - If 1 gene in group: use its expression directly
   - If >1 genes: arithmetic mean across genes in that group (R line 318: `mean(x)`)
   - If 0 genes (group not found): set to 1
2. Combine groups via stoichiometry:
   - Expand: `rep_coeff = repeat(range(n_groups), coeffs)` — repeat each group column by its coefficient
   - Geometric mean across expanded columns: `exp(mean(log(expanded)))` per cell group
   - Exception: if only 1 group with coeff=1, skip geometric mean, use directly

Same procedure for receptor expression.

Final: `prob_mtx = lig_expr @ receptor_expr.T`

**CellChat method (`method='CellChat'`)**:

1. Geometric mean across ALL ligand genes (ignoring group structure): `exp(mean(log(expr[lig_genes])))`
2. Same for receptor genes
3. Hill function: `hill(x, K) = x^2 / (x^2 + K^2)`, default K=0.5
4. `prob_mtx = hill(lig_expr, K) @ hill(receptor_expr, K).T`

**CellPhoneDB method (`method='CellPhoneDB'`)**:

1. Minimum expression across ligand genes per group: `min(expr[lig_genes])`
2. Same for receptor
3. Broadcast: `prob_mtx = (lig_broadcast + rec_broadcast) / 2`
4. Mask: zero where either ligand or receptor expression is zero

All methods: subselect rows/columns to `sender` and `receiver` groups before returning.

### 4.3 `neuron_chat_downstream` — Permutation test + BH-FDR

For one interaction pair:

1. Filter genes to those present in data; update group assignments accordingly
2. Compute observed `prob_mtx` via `cal_prob_mtx`
3. Compute FC:
   - `FC_lig = max(ligand_score) - min(ligand_score)`
   - `FC_rec = max(receptor_score) - min(receptor_score)`
   - `FC = max(FC_lig, FC_rec)`
4. If `M == 0` or `max(prob_mtx) == 0`: return `net = prob_mtx`, `pvalue = NaN * prob_mtx`
5. Permutation loop (j = 1..M):
   - Copy cell_subclass labels
   - Shuffle labels within sender cells (cells whose original label is in sender set)
   - Shuffle labels within receiver cells (independently, cells whose original label is in receiver set)
   - Recompute `prob_mtx_perm` with shuffled labels
   - `count += (prob_mtx_perm > prob_mtx)` elementwise
   - **Sequential rejection**: if `count[i,j] > fdr * M` for any cell pair (i,j), that pair can never pass BH-FDR. Stop tracking it in subsequent iterations.
6. `pvalue = count / M`
7. BH-FDR correction (Benjamini-Hochberg):
   - Flatten pvalue matrix to vector
   - Sort ascending with index tracking
   - `alpha_i = fdr * i / n_tests` for `i = 1..n_tests`
   - Find all positions where `sorted_pvalue[i] < alpha_i`
   - `net = 0`; `net[kept_indices] = prob_mtx[kept_indices]`

Returns: `dict(net, FC, pvalue, net0, info=sum(net), ligand_abundance, target_abundance)`

### 4.4 `run_neuronchat` — Orchestration

For each interaction in DB:
1. Check gene availability:
   - `strict=1`: ALL gene groups must have at least 1 gene present in data
   - `strict=0`: ANY gene group having at least 1 gene is sufficient
2. If check fails: store zero matrices for net, net0, pvalue
3. If check passes: call `backend.permutation_test()`
4. Collect all results into NeuronChat object slots

Parallelism: `joblib.Parallel(n_jobs=n_jobs)` across interactions (CPU backend). GPU backend runs sequentially (GPU parallelizes within each interaction).

---

## 5. Input/Output

### `create_neuronchat`

```python
def create_neuronchat(
    adata: anndata.AnnData,
    db: str = "mouse",           # "mouse", "human", or dict for custom DB
    group_by: str = "cell_type", # adata.obs column name for cell groups
    layer: str | None = None,    # None = adata.X, or adata.layers[layer]
) -> NeuronChat:
```

Steps:
1. Load interaction DB from bundled JSON (`interactionDB_{db}.json`)
2. De-duplicate and sort DB entries by name (`sorted()`)
3. Collect all signaling genes from DB (lig_contributor + receptor_subunit across all entries)
4. Filter to genes present in `adata.var_names`
5. Extract expression matrix for signaling genes, transpose to (cells x genes) as DataFrame
6. Normalize to [0, 1]: divide by global max
7. Add `cell_subclass` column from `adata.obs[group_by]`
8. Build and return `NeuronChat` object

### `merge_neuronchat`

```python
def merge_neuronchat(
    objects: list[NeuronChat],
    names: list[str] | None = None,
    merge_data: bool = False,
    cell_prefix: bool = False,
) -> NeuronChat:
```

Mirrors R: combines net and idents into dicts keyed by dataset name. Checks for duplicate cell barcodes. Merges metadata on common columns. Sets `mode = "merged"`.

### `net_aggregation`

```python
def net_aggregation(
    net: dict[str, np.ndarray],
    method: str = "weight",
    cut_off: float = 0.05,
) -> np.ndarray:
```

Five methods matching R:
- **weight**: `sum(net_j for all j)` — total communication strength
- **count**: `sum((net_j > 0) for all j)` — number of significant interactions
- **weighted_count**: `sum(sum(net_j) * (net_j > 0) for all j)`
- **weighted_count2**: weighted by relative contribution above quantile cutoff: `sum(net_j) / (1e-6 + count_above_quantile) * (net_j > quantile(net_j, cut_off))`
- **weight_threshold**: `sum(net_j * (net_j > quantile(net_j, cut_off)) for all j)`

### Database

**JSON format** (bundled as package data):
```json
{
  "ACh_CHRM1": {
    "lig_contributor": ["CHAT", "SLC18A3"],
    "receptor_subunit": ["CHRM1"],
    "lig_contributor_group": [1, 2],
    "lig_contributor_coeff": [1, 1],
    "receptor_subunit_group": [1],
    "receptor_subunit_coeff": [1],
    "interaction_type": "neural",
    "ligand_type": "neurotransmitter"
  }
}
```

**`update_interaction_db`**: Validates no duplicate name, group/coeff length consistency (`len(group) == len(genes)`, `len(coeff) == len(unique(group))`). Appends new `InteractionEntry`. Returns updated DB dict.

**One-time conversion script** (`scripts/convert_rda_to_json.py`): Uses `pyreadr` to read .rda, writes JSON. Run once during development, not at runtime.

---

## 6. Parallelism, GPU, & Performance

### CPU parallelism

```python
def run_neuronchat(
    object: NeuronChat,
    ...,
    n_jobs: int = 4,         # Conservative default for shared workstation
    device: str = "cpu",     # "cpu" or "cuda"/"cuda:0"/etc.
) -> NeuronChat:
```

- Interactions are independent → `joblib.Parallel(n_jobs=n_jobs)`
- When `device='cuda'`, `n_jobs` is ignored — GPU backend runs interactions sequentially

### GPU backend (PyTorch)

`TorchBackend.permutation_test()`:
1. Pre-compute group index arrays on CPU
2. Move expression data to GPU as `torch.float64` tensor
3. Batch all M permutations:
   - Generate M shuffled label vectors on GPU
   - Compute M group-expression matrices as `(M, n_groups, n_genes)` tensor
   - Compute quantiles per group per permutation via `torch.quantile` (batched)
   - Stoichiometric geometric mean: `torch.exp(torch.mean(torch.log(...)))`
   - Batched matmul: `torch.bmm(lig, rec.transpose(1,2))` → `(M, n_sender, n_receiver)`
   - Count: `(perm > observed).sum(dim=0)` → `(n_sender, n_receiver)`
4. Move results back to CPU, apply BH-FDR in NumPy
5. Return NumPy arrays (same interface as NumpyBackend)

### Sequential rejection

- **CPU backend**: After each permutation, skip cell pairs where `count > fdr * M`
- **GPU backend**: Not applied — GPU throughput makes early stopping counterproductive (branching overhead exceeds saved computation)

### Numba JIT (future optimization)

If profiling shows `cal_expr_by_group` is the bottleneck: `@numba.njit` on the inner quantile-by-group loop. Guarded by `try: import numba` — falls back to pure NumPy. Not in initial implementation.

---

## 7. Dependencies

### Required (runtime)
- `numpy` — core numerics, float64
- `scipy` — sparse matrix support for AnnData
- `pandas` — DataFrame operations for cal_expr_by_group
- `anndata` — AnnData input format
- `joblib` — CPU parallelism across interactions

### Optional (runtime)
- `torch` — GPU backend, only imported if `device='cuda'`
- `numba` — JIT for cal_expr_by_group, only if installed

### Development only
- `pyreadr` — one-time .rda to JSON conversion
- `pytest` — testing

BH-FDR correction is implemented directly (5 lines) — no `statsmodels` dependency.

---

## 8. Testing Strategy

### Numerical correctness (deterministic, M=0)
- Convert R example data (`cortex_data.rda`) to h5ad
- Run R NeuronChat, save intermediate results to CSV
- Run Python NeuronChat with same parameters and `M=0`
- Assert `np.allclose(r_result, py_result, atol=1e-12)` for:
  - `cal_expr_by_group` output
  - `cal_prob_mtx` output (all 3 methods)
  - `net_aggregation` output (all 5 methods)
  - `create_neuronchat` signaling data normalization

### Permutation test validation (statistical)
- Fixed random seed, `M=10`, small data subset
- Compare p-value distributions between R and Python (distributions should match; exact values differ due to different RNG)

### Unit tests
- `update_interaction_db`: validation errors, successful append
- `create_neuronchat`: gene filtering, normalization, group assignment
- `merge_neuronchat`: duplicate cell name detection, slot merging
- Backend contract: both backends produce identical results on small inputs

### Edge cases
- Interaction where no genes present in data → zero matrix
- Single cell type (1x1 probability matrix)
- All-zero expression for a gene group
