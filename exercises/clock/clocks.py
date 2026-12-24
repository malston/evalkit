"""Given: an assistant that turns a spoken time into 24-hour time, in four versions.

It understands "midnight", "noon", and an hour with "am" or "pm", such as "seven am". The hour can follow "half past",
"quarter past" or "quarter to": "half past six pm" is "18:30".

The version under test is `good`, unless the environment variable CLOCK names another one. You do not have to find
the bugs. Each function below says what its version does wrong.
"""
import os

HOURS = ["twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"]
STARTS = {"half past ": 30, "quarter past ": 15, "quarter to ": -15}


def good(spoken: str) -> str:
    """Makes no mistakes: "half past six pm" gives "18:30"."""
    if spoken == "midnight":
        return "00:00"
    if spoken == "noon":
        return "12:00"
    minutes = 0
    for start, extra in STARTS.items():
        if spoken.startswith(start):
            minutes, spoken = extra, spoken[len(start):]
    hour, _, half = spoken.partition(" ")
    if hour not in HOURS or half not in ("am", "pm"):
        raise ValueError(f"this clock does not understand {spoken!r}")
    minutes += 60 * HOURS.index(hour) + (12 * 60 if half == "pm" else 0)
    minutes %= 24 * 60  # a quarter to twelve am is on the day before
    return f"{minutes // 60:02}:{minutes % 60:02}"


def chatty(spoken: str) -> str:
    """Knows the time, but answers in a sentence: "It is 18:30."."""
    return f"It is {good(spoken)}."


def morning_only(spoken: str) -> str:
    """Takes pm for am: "half past six pm" gives "06:30"."""
    return good(spoken.replace(" pm", " am"))


def no_midnight(spoken: str) -> str:
    """Crashes on "midnight", and is right about every other time."""
    if spoken == "midnight":
        raise ValueError("I do not know when midnight is")
    return good(spoken)


VERSIONS = {"good": good, "chatty": chatty, "morning_only": morning_only, "no_midnight": no_midnight}

_name = os.environ.get("CLOCK", "good")
if _name not in VERSIONS:
    raise ValueError(f"CLOCK must be one of {', '.join(VERSIONS)}, got {_name!r}")
clock = VERSIONS[_name]  # the task for your eval
