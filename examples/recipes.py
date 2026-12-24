"""Split a line of a recipe into its item, amount and unit, and grade the answer.

One scorer checks the item against the expected one, and one checks that the
answer is a JSON object with exactly the three keys:

    pip install -e ".[anthropic]"
    export ANTHROPIC_API_KEY=sk-ant-...
    evalkit run examples/recipes.py

Without an API key, set RECIPES_OFFLINE=1 to use a small parser in place of the
model. RECIPES_STUB=v2 switches to a second version of the parser, which gets one
line right that the first gets wrong, and one the other way round.
"""
import json
import os

from evalkit import Eval, ExactMatch, FatalTaskError, JSONMatch, json_field

MODEL = os.environ.get("RECIPES_MODEL", "claude-haiku-5-5")
KEYS = ["item", "amount", "unit"]
UNITS = {"cups", "pinch", "g", "tin", "cloves"}

PROMPT = (
    "The user sends one line of a recipe's ingredient list. Reply with a JSON object and nothing else. "
    'Its keys are "item", "amount" and "unit", each a string, empty when the line does not say. '
    "The item is what you would write on a shopping list, without size or preparation."
)


def model_task():
    """Async task calling Claude. The client is created on first use, not at import."""
    client = None

    async def parse(line: str) -> str:
        nonlocal client
        if client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise FatalTaskError("ANTHROPIC_API_KEY is not set (or set RECIPES_OFFLINE=1)")
            import anthropic
            client = anthropic.AsyncAnthropic()
        response = await client.messages.create(
            model=MODEL, max_tokens=100, system=PROMPT, messages=[{"role": "user", "content": line}])
        return response.content[0].text  # raw, so the format scorer sees what the model wrote

    return parse


def stub_task(line: str) -> str:
    """A parser that knows a few units. Version 1 takes all remaining words as the item, version 2 the last."""
    words = line.split(",")[0].split()
    amount = words.pop(0) if words[0].isdigit() else ""
    unit = words.pop(0) if words[0] in UNITS else ""
    if words[0] == "of":
        words.pop(0)
    item = words[-1] if os.environ.get("RECIPES_STUB") == "v2" else " ".join(words)
    return json.dumps({"item": item, "amount": amount, "unit": unit})


recipes = Eval(
    name="recipes",
    description="recipe lines to JSON",
    dataset="recipes.csv",
    dataset_options={"input_field": "line", "expected_field": "item"},
    task=stub_task if os.environ.get("RECIPES_OFFLINE") else model_task(),
    scorers=[ExactMatch(name="item", extract=json_field("item")), JSONMatch(KEYS, name="format")],
    thresholds={"format": 1.0},
    runner_options={"concurrency": 8, "retries": 2, "timeout_s": 30},
)
