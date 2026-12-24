"""One solution: three cases, each there for a reason, a strict scorer and a threshold."""
from clocks import clock

from evalkit import Dataset, Eval, ExactMatch, Example

clock_eval = Eval(
    name="clock",
    dataset=Dataset([
        Example("morning", "seven am", "07:00"),
        Example("evening", "half past six pm", "18:30"),  # morning_only says 06:30
        Example("midnight", "midnight", "00:00"),  # no_midnight crashes
    ]),
    task=clock,
    # The answer must be the time and nothing else, so chatty fails every case. Contains() would accept it: "18:30"
    # is in "It is 18:30.".
    scorers=[ExactMatch()],
    # Without a threshold, wrong answers never fail a run. chatty and morning_only would get through. no_midnight
    # would not: its crash is an error, and one error in three cases is above the 5% that evalkit allows.
    thresholds={"exact_match": 1.0},
)
