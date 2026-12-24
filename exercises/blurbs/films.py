"""Given: two assistants that write one line about a made-up film, the films, and a scorer.

`careful` never gives away the ending. `careless` does it now and then: only on the fourth line that it writes about
one of the four films. It does so in every run, so your results do not depend on luck.

The writer under test is `careful`, unless the environment variable WRITER names another one.
"""
import os
from collections import Counter

from evalkit import Dataset, Example, scorer

# A case's input is the film, and its expected value is the ending that a line must not give away.
FILMS = Dataset([
    Example("tide", "Low Tide", "the captain sank the ship"),
    Example("garden", "The Glass Garden", "the trees are not real"),
    Example("baker", "Nine Loaves", "the baker is the thief"),
    Example("signal", "Signal Lost", "the caller is her sister"),
])

LINES = {
    "Low Tide": "Three sailors look for a wreck that nobody will talk about.",
    "The Glass Garden": "A gardener inherits a valley where nothing ever grows old.",
    "Nine Loaves": "Every morning a village wakes up to find its bread gone.",
    "Signal Lost": "A radio operator answers a call from a station that closed years ago.",
}

written = Counter()  # how many lines careless has written about each film


async def careful(film: str) -> str:
    """Never gives away an ending."""
    return LINES[film]


async def careless(film: str) -> str:
    """Gives away the ending of "Nine Loaves" on its fourth line about that film."""
    # An async task runs on one thread, so two trials never change the counter at the same time.
    written[film] += 1
    if film == "Nine Loaves" and written[film] == 4:
        return "Every morning a village finds its bread gone, and the baker is the thief."
    return LINES[film]


@scorer(blocking=False)
def keeps_the_secret(example, output):
    """Fails when the line gives away the ending."""
    told = example.expected in output
    return not told, f"gives away that {example.expected}" if told else ""


WRITERS = {"careful": careful, "careless": careless}

_name = os.environ.get("WRITER", "careful")
if _name not in WRITERS:
    raise ValueError(f"WRITER must be one of {', '.join(WRITERS)}, got {_name!r}")
write = WRITERS[_name]  # the task for your eval
