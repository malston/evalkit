"""Your turn: set the trials and the threshold, so that careless fails and careful passes.

Read films.py first. The films, the writers and the scorer are done.
"""
from films import FILMS, keeps_the_secret, write

from evalkit import Eval

blurbs_eval = Eval(
    name="blurbs",
    dataset=FILMS,
    task=write,
    scorers=[keeps_the_secret],
    trials=1,  # TODO: how many times must each film run before the fault can show?
    thresholds={},  # TODO: which number must be how high, so that one slip fails the run?
)
