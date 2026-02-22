"""Full pipeline integration test: create -> run -> aggregate."""

import anndata
import numpy as np
import pandas as pd
import pytest
from neuronchat import (
    create_neuronchat,
    run_neuronchat,
    net_aggregation,
    update_interaction_db,
)


@pytest.fixture
def realistic_adata():
    """Simulated dataset with 200 cells, 50 genes including known DB genes."""
    np.random.seed(0)
    n_cells = 200
    known_genes = [
        "Vip", "Vipr1", "Vipr2", "Npy", "Npy1r", "Npy2r",
        "Gls", "Slc17a6", "Slc17a7", "Slc17a8", "Grin1",
        "Chat", "Slc18a3", "Chrm1", "Chrm2",
    ]
    filler_genes = [f"gene_{i}" for i in range(35)]
    all_genes = known_genes + filler_genes

    X = np.random.rand(n_cells, len(all_genes))
    cell_types = np.random.choice(
        ["Exc_L23", "Exc_L5", "Inh_Pv", "Inh_Sst", "Astro"],
        size=n_cells,
    )
    obs = pd.DataFrame(
        {"cell_type": cell_types},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=all_genes)
    return anndata.AnnData(X=X, obs=obs, var=var)


class TestFullPipeline:
    def test_create_run_aggregate(self, realistic_adata):
        """End-to-end: create -> run (M=0) -> aggregate."""
        obj = create_neuronchat(realistic_adata, db="mouse", group_by="cell_type")
        obj = run_neuronchat(obj, M=0, n_jobs=1)

        # All 5 aggregation methods should work
        for method in ["weight", "count", "weighted_count", "weighted_count2",
                       "weight_threshold"]:
            agg = net_aggregation(obj.net, method=method)
            n_groups = len(sorted(realistic_adata.obs["cell_type"].unique()))
            assert agg.shape == (n_groups, n_groups)

    def test_with_permutations(self, realistic_adata):
        """With actual permutation testing."""
        obj = create_neuronchat(realistic_adata, db="mouse", group_by="cell_type")
        obj = run_neuronchat(obj, M=20, fdr=0.05, n_jobs=2)

        agg = net_aggregation(obj.net, method="weight")
        assert agg.shape[0] == agg.shape[1]
        assert np.all(agg >= 0)

    def test_update_db_then_run(self, realistic_adata):
        """Custom interaction added via update_interaction_db."""
        obj = create_neuronchat(realistic_adata, db="mouse", group_by="cell_type")
        new_db = update_interaction_db(
            obj.db,
            "custom_pair",
            lig_contributor=["Vip"],
            receptor_subunit=["Npy1r"],
        )
        obj.db = new_db
        obj.lr = list(new_db.keys())
        obj = run_neuronchat(obj, M=0, n_jobs=1)
        assert "custom_pair" in obj.net

    def test_cellchat_method(self, realistic_adata):
        obj = create_neuronchat(realistic_adata, db="mouse", group_by="cell_type")
        obj = run_neuronchat(obj, M=0, method="CellChat", K=0.5, n_jobs=1)
        agg = net_aggregation(obj.net, method="weight")
        assert np.all(agg >= 0)

    def test_cellphonedb_method(self, realistic_adata):
        obj = create_neuronchat(realistic_adata, db="mouse", group_by="cell_type")
        obj = run_neuronchat(obj, M=0, method="CellPhoneDB", n_jobs=1)
        agg = net_aggregation(obj.net, method="weight")
        assert np.all(agg >= 0)

    def test_sender_receiver_subset(self, realistic_adata):
        obj = create_neuronchat(realistic_adata, db="mouse", group_by="cell_type")
        obj = run_neuronchat(
            obj, M=0, sender=["Exc_L23", "Exc_L5"], receiver=["Astro"], n_jobs=1
        )
        for name, matrix in obj.net.items():
            assert matrix.shape == (2, 1)
