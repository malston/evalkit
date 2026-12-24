"""One solution: enough trials to see the fault, and a threshold that asks for every trial."""
from films import FILMS, keeps_the_secret, write

from evalkit import Eval

blurbs_eval = Eval(
    name="blurbs",
    dataset=FILMS,
    task=write,
    scorers=[keeps_the_secret],
    # The fault shows on the fourth line about a film, so 1 or 3 trials never see it. With a real model you do not
    # know the number. More trials find rarer faults, and cost more.
    trials=5,
    # careless passes 19 of 20 trials. That is a pass rate of 95%, so a threshold of 0.9 lets it through. pass@k is
    # 100%, because each film passes at least once. pass^k counts the films that pass every trial, here 3 of 4.
    # At 1.0, a pass rate asks for the same thing: no trial may fail. pass^k says it more plainly.
    thresholds={"keeps_the_secret:pass^k": 1.0},
)
