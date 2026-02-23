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
    return TorchBackend(device="cuda:0")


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


# ------------------------------------------------------------------
# Existing tests — CPU delegation matches numpy
# ------------------------------------------------------------------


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


# ------------------------------------------------------------------
# GPU-accelerated permutation tests
# ------------------------------------------------------------------


class TestGPUPermutation:
    def test_permutation_valid_pvalues(self, torch_backend, test_df):
        """GPU permutation_test with M>0 produces valid p-values."""
        result = torch_backend.permutation_test(
            test_df,
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=50, fdr=0.05, seed=42,
        )
        assert np.all(result["pvalue"] >= 0)
        assert np.all(result["pvalue"] <= 1)
        # net should be <= net0 element-wise (FDR filtering only zeroes out)
        assert np.all(result["net"] <= result["net0"] + 1e-15)

    def test_m_zero_gpu_cpu_identical(self, np_backend, torch_backend, test_df):
        """M=0 results are bit-identical between CPU and GPU backends."""
        kwargs = dict(
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1", "lig2"], lig_groups=[1, 2], lig_coeffs=[1.0, 1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=0, fdr=0.05,
        )
        np_res = np_backend.permutation_test(test_df, **kwargs)
        torch_res = torch_backend.permutation_test(test_df, **kwargs)
        np.testing.assert_allclose(torch_res["net"], np_res["net"], atol=1e-12)
        np.testing.assert_allclose(torch_res["net0"], np_res["net0"], atol=1e-12)
        np.testing.assert_array_equal(
            np.isnan(torch_res["pvalue"]), np.isnan(np_res["pvalue"])
        )

    def test_permutation_cellchat_valid(self, torch_backend, test_df):
        """CellChat method with permutations produces valid structure."""
        result = torch_backend.permutation_test(
            test_df,
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=20, fdr=0.05, method="CellChat", K=0.5, seed=123,
        )
        assert result["pvalue"].shape == (3, 3)
        assert np.all(result["pvalue"] >= 0)
        assert np.all(result["pvalue"] <= 1)

    def test_permutation_cellphonedb_valid(self, torch_backend, test_df):
        """CellPhoneDB method with permutations produces valid structure."""
        result = torch_backend.permutation_test(
            test_df,
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=20, fdr=0.05, method="CellPhoneDB", seed=123,
        )
        assert result["pvalue"].shape == (3, 3)
        assert np.all(result["pvalue"] >= 0)
        assert np.all(result["pvalue"] <= 1)


# ------------------------------------------------------------------
# Device parsing
# ------------------------------------------------------------------


class TestDeviceParsing:
    def test_single_cuda_device(self):
        b = TorchBackend(device="cuda:0")
        assert len(b.devices) == 1
        assert b.device == torch.device("cuda:0")

    def test_auto_detect_all_gpus(self):
        b = TorchBackend(device="cuda")
        assert len(b.devices) == torch.cuda.device_count()

    @pytest.mark.skipif(
        torch.cuda.device_count() < 2,
        reason="Need at least 2 GPUs for explicit multi-GPU test",
    )
    def test_explicit_device_list(self):
        b = TorchBackend(device=["cuda:0", "cuda:1"])
        assert len(b.devices) == 2
        assert b.devices[0] == torch.device("cuda:0")
        assert b.devices[1] == torch.device("cuda:1")


# ------------------------------------------------------------------
# Multi-GPU tests
# ------------------------------------------------------------------


class TestMultiGPU:
    @pytest.mark.skipif(
        torch.cuda.device_count() < 2,
        reason="Need at least 2 GPUs for multi-GPU test",
    )
    def test_multi_gpu_m_zero_matches_single(self, test_df):
        """Multi-GPU M=0 produces identical results as single-GPU."""
        single = TorchBackend(device="cuda:0")
        multi = TorchBackend(device=["cuda:0", "cuda:1"])
        kwargs = dict(
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=0, fdr=0.05,
        )
        s_res = single.permutation_test(test_df, **kwargs)
        m_res = multi.permutation_test(test_df, **kwargs)
        np.testing.assert_allclose(m_res["net"], s_res["net"], atol=1e-12)
        np.testing.assert_allclose(m_res["net0"], s_res["net0"], atol=1e-12)

    @pytest.mark.skipif(
        torch.cuda.device_count() < 2,
        reason="Need at least 2 GPUs for multi-GPU test",
    )
    def test_multi_gpu_permutation_valid(self, test_df):
        """Multi-GPU permutation produces valid p-values."""
        multi = TorchBackend(device=["cuda:0", "cuda:1"])
        result = multi.permutation_test(
            test_df,
            sender=["A", "B", "C"], receiver=["A", "B", "C"],
            lig_genes=["lig1"], lig_groups=[1], lig_coeffs=[1.0],
            rec_genes=["rec1"], rec_groups=[1], rec_coeffs=[1.0],
            M=50, fdr=0.05, seed=42,
        )
        assert np.all(result["pvalue"] >= 0)
        assert np.all(result["pvalue"] <= 1)
        assert np.all(result["net"] <= result["net0"] + 1e-15)
