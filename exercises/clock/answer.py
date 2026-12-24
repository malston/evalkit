"""Your turn: write an eval that passes the good clock and fails the three bad ones.

Read clocks.py first. It says what each version does.
"""
from clocks import clock

from evalkit import Dataset, Eval, Example

clock_eval = Eval(
    name="clock",
    dataset=Dataset([
        Example("noon", "noon", "12:00"),  # an id, what is said, and the right answer
        # TODO: add the cases that show what the bad versions do wrong.
    ]),
    task=clock,
    scorers=[],  # TODO: choose a scorer, and import it from evalkit.
    thresholds={},  # TODO: say what share of the cases must pass, from 0 to 1.
)
