"""Estimate how repeatable a case is from n trials of it.

``pass_at_k`` is the chance that at least one of k trials passes, and
``pass_hat_k`` (pass^k) the chance that all k pass. Both are for k trials drawn,
without replacement, from the n that ran. So they count subsets of the observed
trials, and with k = n they say exactly what happened: some trial passed, or
every trial passed.

``change_direction`` says whether a pass count changed by more than chance would
explain between two runs. It uses whole numbers only: as floats, 8/9 - 5/9 comes
out just below the 1/3 it has to reach.
"""
from __future__ import annotations

from math import comb

__all__ = ["pass_at_k", "pass_hat_k", "change_direction"]


def pass_at_k(passes: int, trials: int, k: int) -> float:
    """The chance that at least one of k drawn trials passed."""
    _check_counts(passes, trials, k)
    return 1 - comb(trials - passes, k) / comb(trials, k)


def pass_hat_k(passes: int, trials: int, k: int) -> float:
    """The chance that all k drawn trials passed."""
    _check_counts(passes, trials, k)
    return comb(passes, k) / comb(trials, k)


def change_direction(before: int, before_trials: int, after: int, after_trials: int, *,
                     margin: bool = True) -> int:
    """-1 when the pass count fell by enough to count, 1 when it rose by enough, else 0.

    With n trials in both runs, a change counts from the square root of n trials. With
    different trial counts the pass rates are compared, and must differ by at least
    1/sqrt(n) for the smaller n. ``margin=False`` counts any change in the rate.
    """
    diff = after * before_trials - before * after_trials
    if diff == 0:
        return 0
    if margin and diff ** 2 * min(before_trials, after_trials) < (before_trials * after_trials) ** 2:
        return 0
    return 1 if diff > 0 else -1


def _check_counts(passes: int, trials: int, k: int) -> None:
    # Unchecked, the formulas return numbers for some of these: 3 passes in 5 trials at k=0, or 6 in 5 at k=2.
    if not 1 <= k <= trials:
        raise ValueError(f"k must be between 1 and the number of trials ({trials}), got {k}")
    if not 0 <= passes <= trials:
        raise ValueError(f"passes must be between 0 and the number of trials ({trials}), got {passes}")
