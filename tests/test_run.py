import anndata
import numpy as np
import pandas as pd
import pytest
from neuronchat.core import NeuronChat
from neuronchat.create import create_neuronchat
from neuronchat.run import run_neuronchat


@pytest.fixture
def small_obj():
    """Small NeuronChat object with known genes."""
    np.random.seed(42)
    gene_names = ["Vip", "Vipr1", "Npy", "Npy1r", "Gls", "Slc17a6",
                   "Grin1", "Chrm1", "Chat", "Slc18a3"]
    n_cells = 30
    X = np.random.rand(n_cells, len(gene_names))
    obs = pd.DataFrame(
        {"cell_type": (["Exc"] * 10 + ["Inh"] * 10 + ["Ast"] * 10)},
        index=[f"c{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=gene_names)
    adata = anndata.AnnData(X=X, obs=obs, var=var)
    return create_neuronchat(adata, db="mouse", group_by="cell_type")


class TestRunNeuronChat:
    def test_populates_net_slots(self, small_obj):
        result = run_neuronchat(small_obj, M=0, n_jobs=1)
        assert result.net is not None
        assert result.net0 is not None
        assert result.pvalue is not None
        assert result.fc is not None
        assert result.info is not None
        assert result.ligand_abundance is not None
        assert result.target_abundance is not None

    def test_net_dict_length(self, small_obj):
        result = run_neuronchat(small_obj, M=0, n_jobs=1)
        assert len(result.net) == len(result.db)

    def test_net_matrix_shape(self, small_obj):
        result = run_neuronchat(small_obj, M=0, n_jobs=1)
        n_groups = len(sorted(small_obj.data_signaling["cell_subclass"].unique()))
        for name, matrix in result.net.items():
            assert matrix.shape == (n_groups, n_groups), f"Wrong shape for {name}"

    def test_m_zero_no_filtering(self, small_obj):
        """M=0 means net == net0 (no permutation filtering)."""
        result = run_neuronchat(small_obj, M=0, n_jobs=1)
        for name in result.net:
            np.testing.assert_array_equal(result.net[name], result.net0[name])

    def test_with_permutations(self, small_obj):
        """Smoke test with actual permutations."""
        result = run_neuronchat(small_obj, M=10, fdr=0.05, n_jobs=1)
        for name in result.net:
            net = result.net[name]
            net0 = result.net0[name]
            assert np.all(net <= net0 + 1e-15)

    def test_strict_mode(self, small_obj):
        """strict=1: interactions missing any gene group get zero matrices."""
        result = run_neuronchat(small_obj, M=0, strict=1, n_jobs=1)
        any_zero = any(m.max() == 0 for m in result.net.values())
        assert any_zero

    def test_sender_receiver_subset(self, small_obj):
        """Subset sender/receiver to specific groups."""
        result = run_neuronchat(
            small_obj, M=0, sender=["Exc", "Inh"], receiver=["Ast"], n_jobs=1
        )
        for name, matrix in result.net.items():
            assert matrix.shape == (2, 1)

    def test_parallel_same_as_sequential(self, small_obj):
        """Parallel and sequential should give same results (M=0, deterministic)."""
        result_seq = run_neuronchat(small_obj, M=0, n_jobs=1)
        result_par = run_neuronchat(small_obj, M=0, n_jobs=2)
        for name in result_seq.net:
            np.testing.assert_array_equal(
                result_seq.net[name], result_par.net[name]
            )

    def test_seed_reproducibility(self, small_obj):
        """Same seed with M>0 produces identical results."""
        r1 = run_neuronchat(small_obj, M=20, seed=42, n_jobs=1)
        r2 = run_neuronchat(small_obj, M=20, seed=42, n_jobs=1)
        for name in r1.net:
            np.testing.assert_array_equal(r1.net[name], r2.net[name])
            np.testing.assert_array_equal(r1.pvalue[name], r2.pvalue[name])

    def test_mean_method(self, small_obj):
        """Smoke test with mean_method='mean'."""
        result = run_neuronchat(small_obj, M=0, mean_method="mean", n_jobs=1)
        assert result.net is not None
        assert len(result.net) == len(result.db)

    def test_unsupported_mean_method_raises(self, small_obj):
        """Unsupported mean_method values should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown mean_method"):
            run_neuronchat(small_obj, M=0, mean_method="median", n_jobs=1)

    def test_keep_data_false(self):
        """run_neuronchat works with keep_data=False objects."""
        np.random.seed(42)
        gene_names = ["Vip", "Vipr1", "Npy", "Npy1r"]
        X = np.random.rand(20, len(gene_names))
        obs = pd.DataFrame(
            {"cell_type": (["Exc"] * 10 + ["Inh"] * 10)},
            index=[f"c{i}" for i in range(20)],
        )
        var = pd.DataFrame(index=gene_names)
        adata = anndata.AnnData(X=X, obs=obs, var=var)
        obj = create_neuronchat(
            adata, db="mouse", group_by="cell_type", keep_data=False
        )
        assert obj.data is None
        result = run_neuronchat(obj, M=0, n_jobs=1)
        assert result.net is not None
        assert len(result.net) == len(result.db)
