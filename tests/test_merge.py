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
