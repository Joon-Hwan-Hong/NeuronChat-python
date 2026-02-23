import anndata
import numpy as np
import pandas as pd
import pytest
from neuronchat.create import create_neuronchat
from neuronchat.io import save_h5, load_h5, to_adata
from neuronchat.run import run_neuronchat


@pytest.fixture
def run_obj():
    """Small NeuronChat object with run results."""
    np.random.seed(42)
    gene_names = ["Vip", "Vipr1", "Npy", "Npy1r"]
    X = np.random.rand(20, len(gene_names))
    obs = pd.DataFrame(
        {"cell_type": (["Exc"] * 10 + ["Inh"] * 10)},
        index=[f"c{i}" for i in range(20)],
    )
    var = pd.DataFrame(index=gene_names)
    adata = anndata.AnnData(X=X, obs=obs, var=var)
    obj = create_neuronchat(adata, db="mouse", group_by="cell_type")
    return run_neuronchat(obj, M=10, seed=42, n_jobs=1)


class TestSaveLoadH5:
    def test_round_trip(self, run_obj, tmp_path):
        path = tmp_path / "results.h5"
        save_h5(run_obj, path)
        loaded = load_h5(path)

        assert loaded["mode"] == run_obj.mode
        assert loaded["interaction_names"] == list(run_obj.net.keys())

        for name in run_obj.net:
            np.testing.assert_array_equal(loaded["net"][name], run_obj.net[name])
            np.testing.assert_array_equal(loaded["net0"][name], run_obj.net0[name])
            np.testing.assert_array_equal(loaded["pvalue"][name], run_obj.pvalue[name])

        np.testing.assert_array_equal(loaded["fc"], run_obj.fc)
        np.testing.assert_array_equal(loaded["info"], run_obj.info)
        np.testing.assert_array_equal(
            loaded["ligand_abundance"], run_obj.ligand_abundance
        )
        np.testing.assert_array_equal(
            loaded["target_abundance"], run_obj.target_abundance
        )

    def test_creates_parent_dirs(self, run_obj, tmp_path):
        path = tmp_path / "subdir" / "nested" / "results.h5"
        save_h5(run_obj, path)
        assert path.exists()

    def test_no_results_raises(self, tmp_path):
        from neuronchat.core import NeuronChat
        obj = NeuronChat(
            data=None,
            data_signaling=pd.DataFrame(),
            meta=pd.DataFrame(),
            idents=pd.Categorical([]),
            db={},
            lr=[],
        )
        with pytest.raises(ValueError, match="No results"):
            save_h5(obj, tmp_path / "bad.h5")


class TestToAdata:
    def test_writes_to_uns(self, run_obj):
        adata = anndata.AnnData(
            X=np.zeros((5, 3)),
            obs=pd.DataFrame(index=[f"c{i}" for i in range(5)]),
        )
        to_adata(run_obj, adata)

        assert "neuronchat" in adata.uns
        uns = adata.uns["neuronchat"]
        assert uns["mode"] == run_obj.mode
        assert "net" in uns
        assert "pvalue" in uns

        for name in run_obj.net:
            np.testing.assert_array_equal(uns["net"][name], run_obj.net[name])

    def test_h5ad_round_trip(self, run_obj, tmp_path):
        """Results survive write/read of .h5ad file."""
        anndata.settings.allow_write_nullable_strings = True
        adata = anndata.AnnData(
            X=np.zeros((5, 3)),
            obs=pd.DataFrame(index=[f"c{i}" for i in range(5)]),
        )
        to_adata(run_obj, adata)

        path = tmp_path / "test.h5ad"
        adata.write(path)
        adata2 = anndata.read_h5ad(path)

        uns = adata2.uns["neuronchat"]
        assert uns["mode"] == run_obj.mode
        for name in run_obj.net:
            np.testing.assert_array_equal(uns["net"][name], run_obj.net[name])

    def test_no_results_raises(self):
        from neuronchat.core import NeuronChat
        obj = NeuronChat(
            data=None,
            data_signaling=pd.DataFrame(),
            meta=pd.DataFrame(),
            idents=pd.Categorical([]),
            db={},
            lr=[],
        )
        adata = anndata.AnnData(X=np.zeros((2, 2)))
        with pytest.raises(ValueError, match="No results"):
            to_adata(obj, adata)
