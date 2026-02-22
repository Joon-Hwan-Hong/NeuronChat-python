import numpy as np
import pandas as pd
import pytest
from neuronchat.backends.numpy_backend import NumpyBackend


@pytest.fixture
def backend():
    return NumpyBackend()


@pytest.fixture
def simple_df():
    """3 groups, 3 cells each, 4 genes."""
    np.random.seed(42)
    n_per_group = 3
    groups = ["A"] * n_per_group + ["B"] * n_per_group + ["C"] * n_per_group
    df = pd.DataFrame({
        "lig1": np.random.rand(9),
        "lig2": np.random.rand(9),
        "rec1": np.random.rand(9),
        "rec2": np.random.rand(9),
        "cell_subclass": groups,
    })
    return df


class TestDefaultMethod:
    def test_single_gene_single_group(self, backend, simple_df):
        """Simplest case: 1 lig gene, 1 rec gene, both in group 1."""
        result = backend.cal_prob_mtx(
            simple_df,
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            method=None,
        )
        prob = result["prob_mtx"]
        assert prob.shape == (3, 3)
        # prob_mtx = lig_expr @ rec_expr.T
        lig = result["ligand_score"]
        rec = result["receptor_score"]
        expected = lig.reshape(-1, 1) @ rec.reshape(1, -1)
        np.testing.assert_allclose(prob, expected[:3, :3], atol=1e-14)

    def test_multi_group_stoichiometry(self, backend, simple_df):
        """2 lig groups with coefficients [1, 2] -> expand and geometric mean."""
        result = backend.cal_prob_mtx(
            simple_df,
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1", "lig2"], lig_groups=[1, 2], lig_coeffs=[1, 2],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            method=None,
        )
        prob = result["prob_mtx"]
        assert prob.shape == (3, 3)
        assert prob.max() > 0

    def test_sender_receiver_subset(self, backend, simple_df):
        """Only sender A,B and receiver B,C."""
        result = backend.cal_prob_mtx(
            simple_df,
            sender=["A", "B"], receiver=["B", "C"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            method=None,
        )
        prob = result["prob_mtx"]
        assert prob.shape == (2, 2)


class TestCellChatMethod:
    def test_hill_function(self, backend, simple_df):
        result = backend.cal_prob_mtx(
            simple_df,
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            method="CellChat", K=0.5,
        )
        prob = result["prob_mtx"]
        assert prob.shape == (3, 3)
        lig = result["ligand_score"]
        rec = result["receptor_score"]
        hill_lig = lig ** 2 / (lig ** 2 + 0.5 ** 2)
        hill_rec = rec ** 2 / (rec ** 2 + 0.5 ** 2)
        expected = hill_lig.reshape(-1, 1) @ hill_rec.reshape(1, -1)
        np.testing.assert_allclose(prob, expected[:3, :3], atol=1e-14)

    def test_multi_gene_geometric_mean(self, backend, simple_df):
        """CellChat uses geometric mean across all lig genes."""
        result = backend.cal_prob_mtx(
            simple_df,
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1", "lig2"], lig_groups=[1, 1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            method="CellChat",
        )
        assert result["prob_mtx"].shape == (3, 3)


class TestCellPhoneDBMethod:
    def test_min_and_average(self, backend, simple_df):
        result = backend.cal_prob_mtx(
            simple_df,
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            method="CellPhoneDB",
        )
        prob = result["prob_mtx"]
        assert prob.shape == (3, 3)
        lig = result["ligand_score"]
        rec = result["receptor_score"]
        lig_bcast = lig.reshape(-1, 1) @ np.ones((1, 3))
        rec_bcast = np.ones((3, 1)) @ rec.reshape(1, -1)
        expected = (lig_bcast + rec_bcast) / 2
        expected *= (lig_bcast > 0) * (rec_bcast > 0)
        np.testing.assert_allclose(prob, expected[:3, :3], atol=1e-14)
