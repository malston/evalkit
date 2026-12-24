"""Your turn: write a scorer that says how much of a packing list is right, and what is missing.

The eval below is done. It gives each packing list in trips.py to your scorer.
"""
from trips import TRIPS, pack

from evalkit import Eval, scorer


@scorer
def packed(example, output):
    """`example.expected` is the list of needed things, and `output` is the packing list, a string."""
    # TODO: return the share of the needed things that the list names, and a reason that names the missing ones.
    return 0.0, "this scorer is not written yet"


packing_eval = Eval(name="packing", dataset=TRIPS, task=pack, scorers=[packed])
