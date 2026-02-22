import numpy as np
import pandas as pd
import pytest
from neuronchat.backends.numpy_backend import NumpyBackend


@pytest.fixture
def backend():
    return NumpyBackend()


@pytest.fixture
def perm_df():
    """Deterministic dataset for permutation testing."""
    np.random.seed(123)
    n = 30
    groups = (["TypeA"] * 10 + ["TypeB"] * 10 + ["TypeC"] * 10)
    df = pd.DataFrame({
        "lig1": np.random.rand(n),
        "rec1": np.random.rand(n),
        "cell_subclass": groups,
    })
    return df


class TestPermutationTest:
    def test_m_zero_returns_prob_mtx_directly(self, backend, perm_df):
        result = backend.permutation_test(
            perm_df,
            sender=["TypeA", "TypeB", "TypeC"],
            receiver=["TypeA", "TypeB", "TypeC"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=0, fdr=0.05,
        )
        assert result["net"].shape == (3, 3)
        np.testing.assert_array_equal(result["net"], result["net0"])
        assert np.all(np.isnan(result["pvalue"]))

    def test_all_zero_prob_returns_zero_net(self, backend):
        df = pd.DataFrame({
            "lig1": [0.0, 0.0, 0.0, 0.0],
            "rec1": [0.0, 0.0, 0.0, 0.0],
            "cell_subclass": ["A", "A", "B", "B"],
        })
        result = backend.permutation_test(
            df,
            sender=["A", "B"], receiver=["A", "B"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=100, fdr=0.05,
        )
        np.testing.assert_array_equal(result["net"], np.zeros((2, 2)))

    def test_permutation_produces_valid_pvalues(self, backend, perm_df):
        result = backend.permutation_test(
            perm_df,
            sender=["TypeA", "TypeB", "TypeC"],
            receiver=["TypeA", "TypeB", "TypeC"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=50, fdr=0.05,
        )
        pval = result["pvalue"]
        assert pval.shape == (3, 3)
        assert np.all(pval >= 0)
        assert np.all(pval <= 1)

    def test_net_zeros_where_not_significant(self, backend, perm_df):
        result = backend.permutation_test(
            perm_df,
            sender=["TypeA", "TypeB", "TypeC"],
            receiver=["TypeA", "TypeB", "TypeC"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=50, fdr=0.05,
        )
        net = result["net"]
        net0 = result["net0"]
        nonzero_mask = net != 0
        if nonzero_mask.any():
            np.testing.assert_array_equal(net[nonzero_mask], net0[nonzero_mask])

    def test_fc_is_nonnegative(self, backend, perm_df):
        result = backend.permutation_test(
            perm_df,
            sender=["TypeA", "TypeB", "TypeC"],
            receiver=["TypeA", "TypeB", "TypeC"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=10, fdr=0.05,
        )
        assert result["FC"] >= 0

    def test_info_equals_sum_of_net(self, backend, perm_df):
        result = backend.permutation_test(
            perm_df,
            sender=["TypeA", "TypeB", "TypeC"],
            receiver=["TypeA", "TypeB", "TypeC"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=10, fdr=0.05,
        )
        np.testing.assert_allclose(result["info"], result["net"].sum())

    def test_result_keys(self, backend, perm_df):
        result = backend.permutation_test(
            perm_df,
            sender=["TypeA", "TypeB", "TypeC"],
            receiver=["TypeA", "TypeB", "TypeC"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=10, fdr=0.05,
        )
        expected_keys = {"net", "pvalue", "net0", "FC", "info",
                         "ligand_abundance", "target_abundance"}
        assert set(result.keys()) == expected_keys
