import anndata
import numpy as np
import pandas as pd
import pytest
from neuronchat.create import create_neuronchat, merge_neuronchat
from neuronchat.run import run_neuronchat


def _make_obj(seed, cell_prefix, n_cells=20, gene_names=None):
    np.random.seed(seed)
    if gene_names is None:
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

    def test_cell_prefix_does_not_mutate_input(self):
        """cell_prefix=True should not modify the input objects."""
        obj1 = _make_obj(1, "same")
        obj2 = _make_obj(2, "same")
        original_index_1 = obj1.data_signaling.index.tolist()
        original_index_2 = obj2.data_signaling.index.tolist()
        merge_neuronchat([obj1, obj2], names=["d1", "d2"], cell_prefix=True)
        assert obj1.data_signaling.index.tolist() == original_index_1
        assert obj2.data_signaling.index.tolist() == original_index_2

    def test_cell_prefix_aligns_meta_index(self):
        """cell_prefix=True should rewrite meta.index to match data_signaling."""
        obj1 = _make_obj(1, "same")
        obj2 = _make_obj(2, "same")
        merged = merge_neuronchat(
            [obj1, obj2], names=["d1", "d2"], cell_prefix=True
        )
        assert merged.meta.index.tolist() == merged.data_signaling.index.tolist()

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
        n1 = obj1.data.shape[0]
        n2 = obj2.data.shape[0]
        assert merged.data.shape[0] == n1 + n2

    def test_merge_data_true_with_keep_data_false_raises(self):
        """merge_data=True should raise when objects have no data matrix."""
        obj1 = _make_obj(1, "ds1")
        obj1.data = None
        obj2 = _make_obj(2, "ds2")
        with pytest.raises(ValueError, match="keep_data=False"):
            merge_neuronchat([obj1, obj2], names=["d1", "d2"], merge_data=True)

    def test_merge_data_false_stores_none(self):
        """merge_data=False should store data=None on merged object."""
        obj1 = _make_obj(1, "ds1")
        obj2 = _make_obj(2, "ds2")
        merged = merge_neuronchat([obj1, obj2], names=["d1", "d2"])
        assert merged.data is None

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

    def test_union_signaling_genes(self):
        """Objects with different gene sets should use union of signaling genes."""
        # obj1 has genes A, obj2 has genes A+B — merged should have A+B signaling
        obj1 = _make_obj(1, "ds1", gene_names=["Vip", "Vipr1", "Npy", "Npy1r"])
        obj2 = _make_obj(2, "ds2", gene_names=["Vip", "Vipr1", "Npy", "Npy1r",
                                                  "Gls", "Slc17a6"])
        merged = merge_neuronchat([obj1, obj2], names=["d1", "d2"])
        sig_cols = set(merged.data_signaling.columns) - {"cell_subclass"}
        # Union: all signaling genes from both objects that are in the
        # intersection of full gene sets
        obj1_sig = set(obj1.data_signaling.columns) - {"cell_subclass"}
        obj2_sig = set(obj2.data_signaling.columns) - {"cell_subclass"}
        # Union of signaling genes, intersected with shared full gene set
        shared_full_genes = set(obj1.var_names) & set(obj2.var_names)
        expected = (obj1_sig | obj2_sig) & shared_full_genes
        assert sig_cols == expected

    def test_intersection_fallback_warns_on_mismatch(self):
        """Intersection fallback should warn when gene sets differ."""
        obj1 = _make_obj(1, "ds1", gene_names=["Vip", "Vipr1"])
        obj2 = _make_obj(2, "ds2", gene_names=["Vip", "Vipr1", "Npy", "Npy1r"])
        obj1.data = None  # Force intersection fallback
        obj1.var_names = None
        with pytest.warns(UserWarning, match="intersection"):
            merge_neuronchat([obj1, obj2], names=["d1", "d2"])
