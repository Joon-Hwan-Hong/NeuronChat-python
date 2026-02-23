import anndata
import numpy as np
import pandas as pd
import pytest
from neuronchat.create import create_neuronchat, merge_neuronchat
from neuronchat.run import run_neuronchat


def _make_obj(seed, cell_prefix, n_cells=20):
    np.random.seed(seed)
    gene_names = ["Vip", "Vipr1", "Npy", "Npy1r"]
    X = np.random.rand(n_cells, len(gene_names))
    obs = pd.DataFrame(
        {"cell_type": (["Exc"] * (n_cells // 2) + ["Inh"] * (n_cells // 2))},
        index=[f"{cell_prefix}_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=gene_names)
    adata = anndata.AnnData(X=X, obs=obs, var=var)
    obj = create_neuronchat(adata, db="mouse", group_by="cell_type")
    return run_neuronchat(obj, M=0, n_jobs=1)


class TestMergeNeuronChat:
    def test_basic_merge(self):
        obj1 = _make_obj(1, "ds1")
        obj2 = _make_obj(2, "ds2")
        merged = merge_neuronchat([obj1, obj2], names=["dataset1", "dataset2"])
        assert merged.mode == "merged"
        assert isinstance(merged.net, dict)
        assert "dataset1" in merged.net
        assert "dataset2" in merged.net

    def test_idents_merged(self):
        obj1 = _make_obj(1, "ds1")
        obj2 = _make_obj(2, "ds2")
        merged = merge_neuronchat([obj1, obj2], names=["d1", "d2"])
        assert isinstance(merged.idents, dict)
        assert "d1" in merged.idents
        assert "d2" in merged.idents

    def test_duplicate_cell_names_raises(self):
        obj1 = _make_obj(1, "same")
        obj2 = _make_obj(2, "same")
        with pytest.raises(ValueError, match="[Dd]uplicate"):
            merge_neuronchat([obj1, obj2])

    def test_cell_prefix_avoids_duplicate(self):
        obj1 = _make_obj(1, "same")
        obj2 = _make_obj(2, "same")
        merged = merge_neuronchat(
            [obj1, obj2], names=["d1", "d2"], cell_prefix=True
        )
        assert merged.mode == "merged"

    def test_default_names(self):
        obj1 = _make_obj(1, "a")
        obj2 = _make_obj(2, "b")
        merged = merge_neuronchat([obj1, obj2])
        assert "Dataset_1" in merged.net
        assert "Dataset_2" in merged.net

    def test_merge_data_true(self):
        """merge_data=True should stack the full data matrices."""
        obj1 = _make_obj(1, "ds1")
        obj2 = _make_obj(2, "ds2")
        merged = merge_neuronchat(
            [obj1, obj2], names=["d1", "d2"], merge_data=True
        )
        n1 = obj1.data.shape[0] if obj1.data.ndim == 2 else len(obj1.data)
        n2 = obj2.data.shape[0] if obj2.data.ndim == 2 else len(obj2.data)
        assert merged.data.shape[0] == n1 + n2

    def test_merge_data_gene_dim_mismatch(self):
        """merge_data=True with different gene counts should raise."""
        obj1 = _make_obj(1, "ds1")
        # Create obj2 with different number of genes
        np.random.seed(3)
        gene_names = ["Vip", "Vipr1", "Npy"]  # 3 genes instead of 4
        X = np.random.rand(20, len(gene_names))
        obs = pd.DataFrame(
            {"cell_type": (["Exc"] * 10 + ["Inh"] * 10)},
            index=[f"ds2_{i}" for i in range(20)],
        )
        var = pd.DataFrame(index=gene_names)
        adata = anndata.AnnData(X=X, obs=obs, var=var)
        obj2 = create_neuronchat(adata, db="mouse", group_by="cell_type")
        obj2 = run_neuronchat(obj2, M=0, n_jobs=1)
        with pytest.raises(ValueError, match="gene dimensions differ"):
            merge_neuronchat([obj1, obj2], names=["d1", "d2"], merge_data=True)

    def test_merge_data_true_with_keep_data_false_raises(self):
        """merge_data=True should raise when objects have no data matrix."""
        obj1 = _make_obj(1, "ds1")
        obj1.data = None
        obj2 = _make_obj(2, "ds2")
        with pytest.raises(ValueError, match="keep_data=False"):
            merge_neuronchat([obj1, obj2], names=["d1", "d2"], merge_data=True)

    def test_merge_data_false_works_without_data(self):
        """Default merge (merge_data=False) should work with keep_data=False objects."""
        np.random.seed(1)
        gene_names = ["Vip", "Vipr1", "Npy", "Npy1r"]
        X = np.random.rand(20, len(gene_names))
        obs = pd.DataFrame(
            {"cell_type": (["Exc"] * 10 + ["Inh"] * 10)},
            index=[f"ds1_{i}" for i in range(20)],
        )
        var = pd.DataFrame(index=gene_names)
        adata = anndata.AnnData(X=X, obs=obs, var=var)
        obj1 = create_neuronchat(
            adata, db="mouse", group_by="cell_type", keep_data=False
        )
        obj1 = run_neuronchat(obj1, M=0, n_jobs=1)

        np.random.seed(2)
        X2 = np.random.rand(20, len(gene_names))
        obs2 = pd.DataFrame(
            {"cell_type": (["Exc"] * 10 + ["Inh"] * 10)},
            index=[f"ds2_{i}" for i in range(20)],
        )
        adata2 = anndata.AnnData(X=X2, obs=obs2, var=pd.DataFrame(index=gene_names))
        obj2 = create_neuronchat(
            adata2, db="mouse", group_by="cell_type", keep_data=False
        )
        obj2 = run_neuronchat(obj2, M=0, n_jobs=1)

        merged = merge_neuronchat([obj1, obj2], names=["d1", "d2"])
        assert merged.mode == "merged"
        assert obj1.data is None
        assert obj2.data is None
