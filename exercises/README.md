# Exercises

Hands-on exercises for people who are new to evals. Read [Why evalkit](../docs/why-evalkit.md) first, and look through
the [guide](../docs/guide.md). Do the exercises in order.

Each one has a made-up assistant to test. It is a few lines of Python, so you need no network and no API key.

## Start

1. Install evalkit in a clone of this repository, as the [guide](../docs/guide.md#install) shows. The guide adds the
   `[dev]` extra, which brings pytest. The exercises do not use it, so `pip install -e .` is enough here.
2. Go to the top folder of the clone. All commands below start there.
3. Each exercise has its own folder. Read the given file, then finish `answer.py`. Look for `TODO`.
4. Check your answer as often as you like:

   ```
   python exercises/check.py clock
   ```

   It prints one line for each problem, or says that the answer is right.

You can also run an eval yourself, with the commands below. evalkit saves each run in `runs/`, which git ignores, and
compares it with the run before. You do not need that comparison here.

`solution.py` in the same folder is one right answer, with the reasons for it. Read it when you are done or stuck.
Yours can look different.

## 1. clock: catch three bad versions

An eval that passes tells you nothing until you know what would make it fail. If its cases are too easy or its scorer
is too kind, it stays green while the assistant gets worse, and you ship the worse one.

[clocks.py](clock/clocks.py) has an assistant that turns a spoken time into 24-hour time: "half past six pm" becomes
"18:30". It comes in a good version and three bad ones, and the file says what is wrong with each.

Finish the eval in [answer.py](clock/answer.py), so that `evalkit run` exits with 0 for the good version and with 1 for
each bad one. You need three things:

- **Cases.** For each bad version, find something to say that it gets wrong.
- **A scorer.** The [guide](../docs/guide.md#the-parts) lists the ones that come with evalkit. Think about what each one
  accepts.
- **A threshold.** It says what share of the cases must pass, from 0 to 1. Without one, a wrong answer does not fail the
  run. Its key is the name of the scorer, as the scores show it. See
  [Exit codes and thresholds](../docs/guide.md#exit-codes-and-thresholds).

Run your eval on one version, and look at the scores and the exit code:

```
CLOCK=chatty evalkit run exercises/clock/answer.py
echo $?
```

Then check all four versions with `python exercises/check.py clock`. It names each bad version that got through.

## 2. packing: a score that says what is missing

A bare "failed" sends you back to the output to find out why, for every case. And a scorer that only says yes or no
gives a packing list with one thing missing the same 0 as an empty one, so you cannot see the assistant get better.

[trips.py](packing/trips.py) has packing lists that an assistant wrote for a few trips, and for each trip the things
that must be on the list.

Write the scorer in [answer.py](packing/answer.py), as a function with `@scorer` or as a class. The
[guide](../docs/guide.md#the-parts) says what a scorer can return. For one packing list:

- **The value** is the share of the needed things that the list names, from 0 to 1.
- **It passes** only when nothing is missing. A value of 0.67 can be good news and still not be a pass.
- **The reason** names each missing thing.

Look out for two traps:

- "Maple syrup" does not put a map in your bag.
- A trip without any needed things is a mistake in the data, and must not get a score, not even 0. Read what evalkit
  does [when things go wrong](../docs/guide.md#when-things-go-wrong), and find the way to do that.

Run the eval, and open the report that it names at the end. Your reasons are in the table of failing cases.
With `--no-baseline`, the report is about this run only, and not a comparison with the last one:

```
evalkit run --no-baseline exercises/packing/answer.py
```

Then run `python exercises/check.py packing`. It gives your scorer five outputs of its own, and says which ones it gets
wrong.

## 3. blurbs: right most of the time

A model can answer well three times and badly the fourth. One run can miss that, and a pass rate of 95% can look like
good news. For something that must never happen, such as giving away the ending of a film, once is too often.

[films.py](blurbs/films.py) has two assistants that write one line about a film. `careful` never gives away the ending.
`careless` does it now and then. The scorer, `keeps_the_secret`, is written for you, and fails a line that tells the
ending.

In [answer.py](blurbs/answer.py), set two things, so that `evalkit run` exits with 1 for `careless` and with 0 for
`careful`:

- **The trials**: how many times each film runs.
- **The threshold**: which number must be how high. [Trials](../docs/guide.md#trials) in the guide explains the pass
  rate, pass@k and pass^k.

Try a few settings, and see how the numbers move:

```
WRITER=careless evalkit run exercises/blurbs/answer.py
echo $?
```

Then run `python exercises/check.py blurbs`. It runs your eval for both writers.
