import numpy as np
import pandas as pd
import pytest
from neuronchat.backends.numpy_backend import NumpyBackend


@pytest.fixture
def backend():
    return NumpyBackend()


@pytest.fixture
def sample_df():
    """Simple 6-cell, 3-gene, 2-group dataset."""
    return pd.DataFrame({
        "gene1": [0.1, 0.2, 0.3, 0.7, 0.8, 0.9],
        "gene2": [0.4, 0.5, 0.6, 0.1, 0.2, 0.3],
        "gene3": [0.0, 0.1, 0.2, 0.5, 0.6, 0.7],
        "cell_subclass": ["A", "A", "A", "B", "B", "B"],
    })


class TestCalExprByGroupQuantile:
    def test_output_shape(self, backend, sample_df):
        result, groups = backend.cal_expr_by_group(
            sample_df, ["gene1", "gene2"], mean_method=None
        )
        assert result.shape == (2, 2)
        assert groups == ["A", "B"]

    def test_sorted_group_order(self, backend):
        df = pd.DataFrame({
            "g": [1.0, 2.0, 3.0, 4.0],
            "cell_subclass": ["Z", "Z", "A", "A"],
        })
        result, groups = backend.cal_expr_by_group(df, ["g"])
        assert groups == ["A", "Z"]

    def test_quantile_weighted_values(self, backend):
        """Verify 0.25*Q1 + 0.5*Q2 + 0.25*Q3 matches manual calculation."""
        vals = np.array([0.1, 0.2, 0.3])
        q1 = np.quantile(vals, 0.25, method="linear")
        q2 = np.quantile(vals, 0.50, method="linear")
        q3 = np.quantile(vals, 0.75, method="linear")
        expected = 0.25 * q1 + 0.5 * q2 + 0.25 * q3

        df = pd.DataFrame({
            "g": [0.1, 0.2, 0.3],
            "cell_subclass": ["A", "A", "A"],
        })
        result, _ = backend.cal_expr_by_group(df, ["g"])
        np.testing.assert_allclose(result[0, 0], expected, atol=1e-15)

    def test_single_cell_group(self, backend):
        df = pd.DataFrame({
            "g": [0.5],
            "cell_subclass": ["A"],
        })
        result, _ = backend.cal_expr_by_group(df, ["g"])
        np.testing.assert_allclose(result[0, 0], 0.5)


class TestCalExprByGroupMean:
    def test_mean_method(self, backend, sample_df):
        result, groups = backend.cal_expr_by_group(
            sample_df, ["gene1", "gene2"], mean_method="mean"
        )
        np.testing.assert_allclose(result[0, 0], 0.2, atol=1e-15)
        np.testing.assert_allclose(result[1, 1], 0.2, atol=1e-15)
