"""The eval behind the saved runs in this folder, which evalkit wrote before it had trials.

``WRONG`` names the cases that get a wrong answer. The saved runs came from:

    WRONG=improves  evalkit run spec.py --tag smoke --max-error-rate 1 --no-baseline
    WRONG=regresses evalkit run spec.py --tag smoke --max-error-rate 1 --no-baseline

and the .txt and .md files are what that version printed for them, apart from the wording of
the warning about errors, which has changed since. Don't make them again with newer code:
they show that a run with one trial per case still reads the same.
"""
import os

from evalkit import Contains, Dataset, Eval, Example, ExactMatch, scorer

CASES = Dataset([
    Example(id="steady", input="steady", expected="blue", tags=["smoke", "color"]),
    Example(id="regresses", input="regresses", expected="red", tags=["smoke", "color"]),
    Example(id="improves", input="improves", expected="seven", tags=["smoke", "number"]),
    Example(id="crashes", input="crashes", expected="nine", tags=["smoke", "number"]),
    Example(id="unscored", input="unscored", expected="green", tags=["smoke", "color"]),
    Example(id="left-out", input="left-out", expected="ten", tags=["number"]),
], name="words")

ANSWERS = {case.input: case.expected for case in CASES}


def answer(question):
    if question == "crashes":
        raise RuntimeError("upstream closed the connection")
    return "no idea" if question in os.environ.get("WRONG", "").split(",") else ANSWERS[question]


@scorer(blocking=False)
def short(example, output):
    if example.id == "unscored":
        raise KeyError("length")
    return len(output) < 6


@scorer(blocking=False)
def signed(example, output):
    return output.endswith("."), "no full stop"


words = Eval(name="words", dataset=CASES, task=answer, scorers=[ExactMatch(), Contains(), short, signed])
