import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

from neuronchat.backends.torch_backend import TorchBackend
from neuronchat.backends.numpy_backend import NumpyBackend


@pytest.fixture
def np_backend():
    return NumpyBackend()


@pytest.fixture
def torch_backend():
    return TorchBackend(device="cuda")


@pytest.fixture
def test_df():
    np.random.seed(42)
    n = 30
    groups = ["A"] * 10 + ["B"] * 10 + ["C"] * 10
    return pd.DataFrame({
        "lig1": np.random.rand(n),
        "lig2": np.random.rand(n),
        "rec1": np.random.rand(n),
        "cell_subclass": groups,
    })


class TestTorchBackendMatchesNumpy:
    def test_cal_expr_by_group_matches(self, np_backend, torch_backend, test_df):
        np_result, np_groups = np_backend.cal_expr_by_group(test_df, ["lig1", "lig2"])
        torch_result, torch_groups = torch_backend.cal_expr_by_group(test_df, ["lig1", "lig2"])
        assert np_groups == torch_groups
        np.testing.assert_allclose(torch_result, np_result, atol=1e-12)

    def test_cal_prob_mtx_default_matches(self, np_backend, torch_backend, test_df):
        kwargs = dict(
            df=test_df,
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1", "lig2"], lig_groups=[1, 2], lig_coeffs=[1.0, 1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            method=None,
        )
        np_res = np_backend.cal_prob_mtx(**kwargs)
        torch_res = torch_backend.cal_prob_mtx(**kwargs)
        np.testing.assert_allclose(
            torch_res["prob_mtx"], np_res["prob_mtx"], atol=1e-12
        )

    def test_cal_prob_mtx_cellchat_matches(self, np_backend, torch_backend, test_df):
        kwargs = dict(
            df=test_df,
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            method="CellChat", K=0.5,
        )
        np_res = np_backend.cal_prob_mtx(**kwargs)
        torch_res = torch_backend.cal_prob_mtx(**kwargs)
        np.testing.assert_allclose(
            torch_res["prob_mtx"], np_res["prob_mtx"], atol=1e-12
        )

    def test_permutation_test_keys(self, torch_backend, test_df):
        result = torch_backend.permutation_test(
            test_df,
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=10, fdr=0.05,
        )
        expected_keys = {"net", "pvalue", "net0", "FC", "info",
                         "ligand_abundance", "target_abundance"}
        assert set(result.keys()) == expected_keys

    def test_m_zero_matches_numpy(self, np_backend, torch_backend, test_df):
        kwargs = dict(
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=0, fdr=0.05,
        )
        np_res = np_backend.permutation_test(test_df, **kwargs)
        torch_res = torch_backend.permutation_test(test_df, **kwargs)
        np.testing.assert_allclose(torch_res["net"], np_res["net"], atol=1e-12)
        np.testing.assert_allclose(torch_res["net0"], np_res["net0"], atol=1e-12)
