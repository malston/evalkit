"""One solution: a function that compares whole words, and returns the share and what is missing."""
import re

from trips import TRIPS, pack

from evalkit import Eval, scorer


@scorer
def packed(example, output):
    if not example.expected:
        # Nothing to look for. A pass here would hide a mistake in the data, so stop. evalkit records the error on
        # this case, and the run goes on.
        raise ValueError(f"trip {example.id!r} has no needed things")
    # Whole words, because "map" is in "maple". Lower case, because a list can start with "Water".
    words = re.findall(r"\w+", output.lower())
    missing = [thing for thing in example.expected if thing not in words]
    share = 1 - len(missing) / len(example.expected)
    # With a value and a reason, evalkit passes only a value of 1, so a list with one thing missing fails. To set
    # the bar somewhere else, return a Score with `passed`.
    return share, f"missing: {', '.join(missing)}" if missing else ""


packing_eval = Eval(name="packing", dataset=TRIPS, task=pack, scorers=[packed])
