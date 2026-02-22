import numpy as np
import pytest
from neuronchat.aggregation import net_aggregation


@pytest.fixture
def net_list():
    """3 interaction networks, each 2x2."""
    return {
        "int1": np.array([[0.5, 0.0], [0.3, 0.1]]),
        "int2": np.array([[0.0, 0.2], [0.0, 0.4]]),
        "int3": np.array([[0.1, 0.0], [0.0, 0.0]]),
    }


class TestNetAggregation:
    def test_weight(self, net_list):
        result = net_aggregation(net_list, method="weight")
        expected = np.array([[0.6, 0.2], [0.3, 0.5]])
        np.testing.assert_allclose(result, expected)

    def test_count(self, net_list):
        result = net_aggregation(net_list, method="count")
        expected = np.array([[2, 1], [1, 2]])
        np.testing.assert_array_equal(result, expected)

    def test_weighted_count(self, net_list):
        result = net_aggregation(net_list, method="weighted_count")
        expected = np.array([
            [0.9 + 0.0 + 0.1, 0.0 + 0.6 + 0.0],
            [0.9 + 0.0 + 0.0, 0.9 + 0.6 + 0.0],
        ])
        np.testing.assert_allclose(result, expected)

    def test_weight_threshold(self, net_list):
        result = net_aggregation(net_list, method="weight_threshold", cut_off=0.5)
        assert result.shape == (2, 2)
        assert np.all(result >= 0)

    def test_default_is_weight(self, net_list):
        result_default = net_aggregation(net_list)
        result_weight = net_aggregation(net_list, method="weight")
        np.testing.assert_array_equal(result_default, result_weight)

    def test_invalid_method_raises(self, net_list):
        with pytest.raises(ValueError):
            net_aggregation(net_list, method="invalid")
