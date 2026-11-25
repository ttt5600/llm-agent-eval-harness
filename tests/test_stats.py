import pytest

from agent_eval.stats import bootstrap_mean, paired_bootstrap_diff, verdict


def test_estimate_is_the_observed_mean_not_the_resample_mean():
    values = [1.0] * 7 + [0.0] * 3
    ci = bootstrap_mean(values, n_boot=2000, seed=1)
    assert ci.estimate == 0.7 and ci.n == 10
    assert ci.low <= 0.7 <= ci.high


def test_bootstrap_is_deterministic_given_a_seed():
    values = [1, 0, 1, 1, 0, 1, 0, 1]
    assert bootstrap_mean(values, seed=3) == bootstrap_mean(values, seed=3)


def test_interval_narrows_with_more_tasks():
    small = bootstrap_mean([1, 0] * 10, seed=0)
    large = bootstrap_mean([1, 0] * 200, seed=0)
    assert (large.high - large.low) < (small.high - small.low) / 3


def test_constant_values_give_a_zero_width_interval():
    ci = bootstrap_mean([1.0] * 12)
    assert ci.low == ci.high == ci.estimate == 1.0


def test_paired_verdicts():
    same = [1, 0, 1, 1, 0]
    assert verdict(paired_bootstrap_diff(same, same)) == "identical on every task"

    base = [0.0] * 40
    better = [1.0] * 10 + [0.0] * 30
    assert verdict(paired_bootstrap_diff(better, base)) == "candidate better"
    assert verdict(paired_bootstrap_diff(base, better)) == "candidate worse"

    mixed_base = [1, 0, 1, 0, 1, 1, 1, 1, 1, 1]
    mixed_cand = [0, 1, 1, 1, 0, 1, 1, 1, 1, 1]
    assert verdict(paired_bootstrap_diff(mixed_cand, mixed_base)) == "not distinguishable"


def test_paired_requires_equal_lengths():
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1, 0], [1])
