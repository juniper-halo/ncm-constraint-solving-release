from shared.eval.stats import bootstrap_ci, mcnemar


def test_bootstrap_ci_brackets_mean():
    mean, lo, hi = bootstrap_ci([0, 1] * 50)
    assert lo <= mean <= hi and mean == 0.5


def test_mcnemar():
    assert mcnemar([1, 1, 0], [1, 1, 0]) == 1.0
    assert mcnemar([1] * 20, [0] * 20) < 1e-5
