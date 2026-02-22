import numpy as np
from neuronchat._utils import bh_fdr_filter


def test_bh_fdr_basic():
    """Small example where some p-values pass and some don't."""
    prob_mtx = np.array([[0.8, 0.6], [0.4, 0.2]])
    pvalue = np.array([[0.01, 0.04], [0.5, 0.8]])
    net = bh_fdr_filter(prob_mtx, pvalue, fdr=0.05)
    # 4 tests, sorted: 0.01, 0.04, 0.5, 0.8
    # alpha_i: 0.0125, 0.025, 0.0375, 0.05
    # 0.01 < 0.0125 -> pass
    # 0.04 > 0.025 -> fail
    expected = np.zeros_like(prob_mtx)
    expected[0, 0] = 0.8
    np.testing.assert_array_equal(net, expected)


def test_bh_fdr_all_significant():
    prob_mtx = np.array([[1.0, 2.0], [3.0, 4.0]])
    pvalue = np.array([[0.001, 0.002], [0.003, 0.004]])
    net = bh_fdr_filter(prob_mtx, pvalue, fdr=0.05)
    np.testing.assert_array_equal(net, prob_mtx)


def test_bh_fdr_none_significant():
    prob_mtx = np.array([[1.0, 2.0], [3.0, 4.0]])
    pvalue = np.array([[0.9, 0.8], [0.7, 0.6]])
    net = bh_fdr_filter(prob_mtx, pvalue, fdr=0.05)
    np.testing.assert_array_equal(net, np.zeros_like(prob_mtx))


def test_bh_fdr_matches_r_algorithm():
    """Reproduce exact R algorithm."""
    prob_mtx = np.array([[0.5, 0.3, 0.7],
                         [0.1, 0.9, 0.2],
                         [0.4, 0.6, 0.8]])
    pvalue = np.array([[0.001, 0.03, 0.15],
                       [0.8, 0.005, 0.6],
                       [0.02, 0.1, 0.9]])
    net = bh_fdr_filter(prob_mtx, pvalue, fdr=0.05)
    # 9 tests, sorted: 0.001, 0.005, 0.02, 0.03, 0.1, 0.15, 0.6, 0.8, 0.9
    # alpha_i:         0.0056, 0.011, 0.017, 0.022, 0.028, 0.033, 0.039, 0.044, 0.05
    # 0.001<0.0056 pass, 0.005<0.011 pass, 0.02>0.017 fail
    expected = np.zeros_like(prob_mtx)
    expected[0, 0] = 0.5   # p=0.001
    expected[1, 1] = 0.9   # p=0.005
    np.testing.assert_array_equal(net, expected)
