"""docs/how-it-works.html says what evalkit does, stands alone, and loads nothing.

The first tests read the page with the standard library. The rest run the page's own copy
of evalkit's rules, as it stands in the page, with Node, and compare each answer with evalkit's.
"""
import json
import os
import random
import re
import shutil
import subprocess
from dataclasses import replace
from functools import lru_cache
from html.parser import HTMLParser
from itertools import groupby, product
from pathlib import Path

import pytest

from evalkit import (Dataset, ExactMatch, Example, Runner, Score, compare_runs, load_evals,
                     render_comparison)
from evalkit.runner import DEFAULT_CASE_THRESHOLD

REPO = Path(__file__).resolve().parent.parent
PAGE = REPO / "docs" / "how-it-works.html"
REPO_URL = "https://github.com/malston/evalkit/blob/main/"
VOID_TAGS = {"br", "hr", "img", "input", "link", "meta"}


class Element:
    def __init__(self, tag, attrs, parents):
        self.tag, self.attrs, self.parents, self.text = tag, attrs, parents, ""

    def inside(self, tag, **attrs):
        return any(p.tag == tag and attrs.items() <= p.attrs.items() for p in self.parents)


class Page(HTMLParser):
    """Every element of a page, in order, each with its attributes, its parents and its text."""

    def __init__(self, html):
        super().__init__()
        self.html, self.elements, self._open = html, [], []
        self.feed(html)
        self.close()
        assert not self._open, f"never closed: {[e.tag for e in self._open]}"

    def handle_starttag(self, tag, attrs):
        element = Element(tag, dict(attrs), list(self._open))
        self.elements.append(element)
        if tag not in VOID_TAGS:
            self._open.append(element)

    def handle_endtag(self, tag):
        assert self._open and self._open[-1].tag == tag, f"line {self.getpos()[0]}: </{tag}> closes nothing"
        self._open.pop()

    def handle_data(self, data):
        for element in self._open:
            element.text += data

    def all(self, *tags, **attrs):
        return [e for e in self.elements if (not tags or e.tag in tags) and attrs.items() <= e.attrs.items()]


@pytest.fixture(scope="module")
def page():
    return Page(PAGE.read_text(encoding="utf-8"))


# ---- the page stands alone -----------------------------------------------

LOADING_TAGS = {"audio", "base", "embed", "iframe", "image", "img", "link", "object", "source", "track", "video"}
LOADING_ATTRS = {"action", "background", "formaction", "ping", "poster", "src", "srcset", "xlink:href"}
LOADING_CODE = re.compile(r"@import|url\(|\bimport\b\s*[({'\"*\w]|\b(?:fetch|importScripts|sendBeacon)\s*\(|"
                          r"\b(?:XMLHttpRequest|WebSocket|WebTransport|EventSource|Worker|SharedWorker|Image)\b")


def loads(page):
    """Everything in the page that would make a browser ask for something."""
    found = [f"<{e.tag}>" for e in page.elements if e.tag in LOADING_TAGS]
    found += [f"{a}=" for e in page.elements for a in e.attrs if a in LOADING_ATTRS]
    code = [e.text for e in page.all("script", "style")] + [v or "" for e in page.elements
                                                            for a, v in e.attrs.items() if a == "style"]
    return found + [m.group() for text in code for m in LOADING_CODE.finditer(text)]


def test_the_page_loads_nothing(page):
    assert loads(page) == []


@pytest.mark.parametrize("html", [
    "<script src='x.js'></script>", "<img alt=''>", "<link rel='stylesheet' href='x.css'>",
    "<style>@import 'x.css';</style>", "<style>p { background: url(https://example.com/x.png) }</style>",
    "<p style='background: url(x.png)'></p>", "<script>fetch('x')</script>", "<script>new XMLHttpRequest()</script>",
    "<script>new WebSocket('ws://x')</script>", "<script>import x from './x.js'</script>",
    "<script>import('./x.js')</script>"])
def test_each_way_to_load_something_is_noticed(html):
    assert loads(Page(html))


def test_the_browser_is_told_to_load_nothing(page):
    [policy] = page.all("meta", **{"http-equiv": "Content-Security-Policy"})
    assert policy.attrs["content"].split("; ") == [
        "default-src 'none'", "style-src 'unsafe-inline'", "script-src 'unsafe-inline'",
        "base-uri 'none'", "form-action 'none'"]


# ---- its parts fit together ----------------------------------------------

def test_every_id_is_there_once(page):
    ids = [e.attrs["id"] for e in page.elements if "id" in e.attrs]
    assert sorted(ids) == sorted(set(ids))


def test_the_menu_lists_each_section_once_and_in_order(page):
    links = [e.attrs["href"] for e in page.all("a") if e.inside("nav")]
    assert links == ["#" + e.attrs["id"] for e in page.all("section")]


def test_every_reference_inside_the_page_has_a_target(page):
    ids = {e.attrs["id"] for e in page.elements if "id" in e.attrs}
    used = {e.attrs["href"][1:] for e in page.all("a") if e.attrs["href"].startswith("#")}
    used |= {id for e in page.elements for a in ("for", "aria-controls", "aria-labelledby", "aria-describedby")
             for id in (e.attrs.get(a) or "").split()}
    assert used - ids == set()


def test_headings_do_not_skip_a_level(page):
    levels = [int(e.tag[1]) for e in page.all("h1", "h2", "h3", "h4", "h5", "h6")]
    assert levels[0] == 1 and levels.count(1) == 1
    assert all(b - a <= 1 for a, b in zip(levels, levels[1:]))


def test_every_control_has_a_label(page):
    labelled = {e.attrs.get("for") for e in page.all("label") if e.text.strip()}
    unlabelled = [e.attrs for e in page.all("input", "select", "textarea")
                  if not (e.attrs.get("id") in labelled or e.attrs.get("aria-label")
                          or any(p.tag == "label" and p.text.strip() for p in e.parents))]
    unlabelled += [e.attrs for e in page.all("button") if not (e.text.strip() or e.attrs.get("aria-label"))]
    assert unlabelled == []


# ---- its sources exist ---------------------------------------------------

def anchors(markdown):
    """The link target that GitHub gives each heading of a Markdown file."""
    headings = re.findall(r"^#+ (.+)$", re.sub(r"^```.*?^```", "", markdown, flags=re.M | re.S), flags=re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


def test_every_section_names_its_sources(page):
    for section in page.all("section"):
        links = [e for e in page.all("a") if section in e.parents and e.inside("footer")]
        assert links, f"#{section.attrs['id']} names no source"
        assert all(e.attrs["href"].startswith(REPO_URL) for e in links)


def test_every_link_out_of_the_page_leads_to_a_file_in_the_repo(page):
    for link in page.all("a"):
        href = link.attrs["href"]
        if href.startswith("#") or href == "https://github.com/malston/evalkit":
            continue
        assert href.startswith(REPO_URL), href
        path, _, anchor = href[len(REPO_URL):].partition("#")
        assert (REPO / path).is_file(), href
        if anchor:
            assert anchor in anchors((REPO / path).read_text(encoding="utf-8")), href


# ---- its facts are evalkit's ---------------------------------------------

def test_each_fact_is_there_once_and_is_what_evalkit_says(page, monkeypatch):
    monkeypatch.setenv("RECIPES_OFFLINE", "1")
    [recipes] = load_evals(str(REPO / "examples" / "recipes.py"))
    [eggs] = [r for r in recipes.runner().run(recipes.load_dataset()) if r.example.id == "eggs"]
    passed = {True: "passed", False: "failed"}
    assert sorted((e.attrs["data-fact"], e.text) for e in page.elements if "data-fact" in e.attrs) == sorted({
        "default-case-threshold": f"{DEFAULT_CASE_THRESHOLD:g}",
        "eggs-input": eggs.example.input,
        "eggs-expected": eggs.example.expected,
        "eggs-output": eggs.output,
        "eggs-item": f"{eggs.scores['item'].value:g}, {passed[eggs.scores['item'].passed]}",
        "eggs-format": f"{eggs.scores['format'].value:g}, {passed[eggs.scores['format'].passed]}",
        "eggs-average": f"{eggs.case_score:g}",
        "eggs-verdict": passed[eggs.passed],
    }.items())


# ---- its rules are evalkit's ---------------------------------------------

ASK_RULES = """
const calls = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(calls.map(([rule, input]) => rules[rule](input))));
"""


def find_node():
    node = shutil.which("node")
    if node is None:
        why = "needs Node (https://nodejs.org), which runs the rules in docs/how-it-works.html"
        # GitHub Actions always sets CI, and has Node: a skip there would hide that nothing was compared.
        if os.environ.get("CI") == "true":
            pytest.fail(why)
        pytest.skip(why)
    return node


@pytest.mark.parametrize("ci, outcome", [("true", pytest.fail.Exception), ("", pytest.skip.Exception)])
def test_without_node_the_comparison_fails_in_ci_and_is_skipped_elsewhere(ci, outcome, monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("CI", ci)
    with pytest.raises(outcome, match="needs Node"):
        find_node()


def offered(page, name):
    """Every value that the page's controls with this name let a reader choose."""
    choices = set()
    for control in page.all("input", "select", name=name):
        if control.tag == "select":
            choices.add(tuple(json.loads(o.attrs["value"]) for o in page.all("option") if control in o.parents))
        elif control.attrs["type"] == "checkbox":
            choices.add((False, True))
        else:
            assert control.attrs["type"] == "range" and "step" not in control.attrs
            choices.add(tuple(range(int(control.attrs["min"]), int(control.attrs["max"]) + 1)))
    [values] = choices  # the same in every row
    return values


@pytest.fixture(scope="module")
def asked(page):
    """What each test asks the page: rule name to inputs."""
    return {"caseVerdict": case_inputs(page), "compareRuns": two_run_inputs(page), "percent": [n / d for d in range(1, 101) for n in range(d + 1)]}


@pytest.fixture(scope="module")
def answered(page, asked):
    """(input, the page's answer) for each input, by rule. One call to Node answers them all."""
    node = find_node()
    [rules] = page.all("script", id="rules")
    calls = [(rule, input) for rule, inputs in asked.items() for input in inputs]
    done = subprocess.run([node, "-e", rules.text + ASK_RULES], input=json.dumps(calls), capture_output=True,
                          text=True, encoding="utf-8", timeout=60)
    assert (done.returncode, done.stderr) == (0, "")
    answers = iter(json.loads(done.stdout))
    return {rule: [(input, next(answers)) for input in inputs] for rule, inputs in asked.items()}


def differences(pairs):
    """The first few (input, page, evalkit) where the page and evalkit differ. There must be something to compare."""
    pairs = list(pairs)
    assert pairs
    return [p for p in pairs if p[1] != p[2]][:3]


def test_the_page_rounds_a_percentage_as_python_does(answered):
    assert differences((x, text, f"{x:.1%}") for x, text in answered["percent"]) == []


# ---- does the case pass? ---

def case_inputs(page):
    scores, weights, thresholds = (offered(page, name) for name in ("score", "weight", "threshold"))
    flags = offered(page, "passed")
    assert offered(page, "required") == offered(page, "task-failed") == flags

    def ask(values, passes, required, weights, threshold, failed=False):
        return {"scorers": [{"score": v, "passed": p, "required": r, "weight": w}
                            for v, p, r, w in zip(values, passes, required, weights)],
                "threshold": threshold, "taskFailed": failed}

    two = list(product(scores, repeat=2))
    return [
        *(ask(v, p, r, (1, 1), t) for r in product(flags, repeat=2) for t in thresholds
          for v in two for p in product(flags, repeat=2)),
        *(ask(v, (True, False), (True, False), w, t) for w in product(weights, repeat=2) for t in thresholds
          for v in two),
        *(ask(v, (True, True, False), r, w, t) for r in [(False,) * 3, (True, True, False), (False, False, True)]
          for w in [(1, 1, 1), (1, 2, 3), (3, 0, 1), (0, 0, 2)] for t in thresholds
          for v in product((0, 0.5, 1), repeat=3)),
        *(ask((1, 1), (True, True), r, (1, 1), t, True) for r in product(flags, repeat=2) for t in thresholds),
    ]


class Given:
    """A scorer that gives the score and the pass that the case says it gives."""
    blocking = False

    def __init__(self, index):
        self.index, self.name = index, f"scorer-{index}"

    def score(self, example, output):
        return Score(self.name, *output[self.index])


async def answer_with_scores(graded):
    if graded is None:
        raise RuntimeError("the task failed")
    return graded


@lru_cache(maxsize=None)
def evalkit_verdicts(graded, weights, case_threshold=0.0, required=()):
    """What evalkit makes of cases with these (score, passed) pairs per scorer, or None for a failed task."""
    dataset = Dataset([Example(str(i), pairs) for i, pairs in enumerate(graded)])
    return Runner(answer_with_scores, [Given(i) for i in range(len(weights))], case_threshold=case_threshold,
                  weights={f"scorer-{i}": w for i, w in enumerate(weights)}, required=required).run(dataset).results


def case_settings(asked_and_answered):
    case = asked_and_answered[0]
    return case["threshold"], [(s["required"], s["weight"]) for s in case["scorers"]]


def test_a_case_passes_on_the_page_when_it_passes_in_evalkit(answered):
    pairs = []
    for (threshold, scorers), group in groupby(answered["caseVerdict"], key=case_settings):
        cases, answers = zip(*group)
        required = tuple(f"scorer-{i}" for i, (needed, _) in enumerate(scorers) if needed)
        graded = tuple(None if case["taskFailed"] else tuple((s["score"], s["passed"]) for s in case["scorers"])
                       for case in cases)
        weights = tuple(weight for _, weight in scorers)
        if not any(weights):
            with pytest.raises(ValueError, match="at least one must be positive"):
                evalkit_verdicts(graded, weights, threshold)
            pairs += [(case, answer, {"setupMistake": True}) for case, answer in zip(cases, answers)]
            continue
        # Each rule on its own too, to learn from evalkit which one failed the case.
        runs = zip(evalkit_verdicts(graded, weights, threshold, required),
                   evalkit_verdicts(graded, weights, threshold),
                   evalkit_verdicts(graded, weights, required=required))
        for case, answer, (both, average, needed) in zip(cases, answers, runs):
            reasons = ["task"] if both.error else [
                *([] if average.passed else ["average"]), *([] if needed.passed else ["required"])]
            pairs.append((case, answer, {"average": both.case_score, "averageText": f"{both.case_score:.1%}",
                                         "passed": both.passed, "reasons": reasons}))
    assert differences(pairs) == []


# ---- what changed between two runs? ---

def two_runs(trials, *cases, always=False):
    """What to ask about cases given as (passed, errored) in the baseline, then in the new run."""
    return {"trials": trials, "mustAlwaysPass": always, "cases": [
        {"before": {"passed": bp, "errored": be}, "after": {"passed": ap, "errored": ae}}
        for (bp, be), (ap, ae) in cases]}


def counts(trials):
    """Every (passed, errored) that one case can have."""
    return [(p, e) for p in range(trials + 1) for e in range(trials + 1 - p)]


FALLS_BY_2 = ((5, 0), (3, 0))
SPEC_EXAMPLES = [
    two_runs(5, ((5, 0), (2, 0))),
    two_runs(5, FALLS_BY_2),
    two_runs(5, *[FALLS_BY_2] * 4),
    two_runs(5, *[FALLS_BY_2] * 2, *[((5, 0), (5, 0))] * 2),
    two_runs(5, ((5, 0), (4, 0)), always=True),
    two_runs(5, ((5, 0), (2, 2))),
    two_runs(5, *[((5, 0), (3, 2))] * 4),
    two_runs(9, ((8, 0), (5, 0))),
    two_runs(5, ((3, 0), (2, 3)), always=True),
    two_runs(5, ((2, 3), (5, 0))),
    two_runs(5, ((5, 0), (3, 1))),
    two_runs(5, ((5, 0), (2, 2)), *[FALLS_BY_2] * 3),
    two_runs(5, ((4, 0), (5, 0)), always=True),
    two_runs(5, ((5, 0), (4, 1)), ((4, 1), (4, 0)), always=True),
    two_runs(5, ((5, 0), (4, 1)), ((4, 1), (4, 0))),
    two_runs(5, ((5, 0), (1, 0)), *[FALLS_BY_2] * 3),  # a regressed case keeps the suite check silent
    two_runs(5, ((5, 0), (1, 0)), ((1, 0), (5, 0))),
]


def two_run_inputs(page):
    trials, sizes, always = (offered(page, name) for name in ("trials", "case-count", "must-always-pass"))
    for name in ("before-passed", "before-errored", "after-passed", "after-errored"):
        assert offered(page, name) == (0, *trials)
    dice = random.Random(0)
    mixes = [two_runs(n, *[(dice.choice(counts(n)), dice.choice(counts(n))) for _ in range(size)], always=a)
             for n in trials for size in sizes for a in always for _ in range(8)]
    return [
        *(two_runs(n, ((b, 0), (a, 0)), always=m) for n in trials for m in always
          for b, a in product(range(n + 1), repeat=2)),
        *(two_runs(n, change, always=m) for n in range(1, 6) for m in always for change in product(counts(n), repeat=2)),
        *SPEC_EXAMPLES, *mixes]


@lru_cache(maxsize=None)
def saved_run(trials, cases):
    """A run in which each case passes and errors as often as its (passed, errored) says."""
    left = [iter(["right"] * p + [None] * e + ["wrong"] * (trials - p - e)) for p, e in cases]

    async def answer(case):
        text = next(left[case])
        if text is None:
            raise RuntimeError("the task failed")
        return text

    dataset = Dataset([Example(str(i), i, "right") for i in range(len(cases))])
    return Runner(answer, [ExactMatch(name="correct")], trials=trials).run(dataset)


# A scorer must always pass because of its own pass rate or pass^k, and because of nothing else.
ALWAYS = [{"correct": 1.0}, {"correct:pass_rate": 1.0}, {"correct:pass^k": 1.0}]
NOT_ALWAYS = [{}, {"correct": 0.99}, {"correct:pass@k": 1.0}, {"correct:mean": 1.0}, {"case": 1.0, "case:pass^k": 1.0}]


@lru_cache(maxsize=None)
def evalkit_comparison(trials, before, after, thresholds):
    baseline, new = saved_run(trials, before), saved_run(trials, after)
    return compare_runs(baseline, replace(new, config={**new.config, "thresholds": dict(thresholds)}))


def evalkit_words(comparison):
    """evalkit's word for each case, and for the total over all cases (None when it says nothing about it)."""
    words = dict.fromkeys((r.example.id for r in comparison.candidate.results), "no change")
    words[None] = None
    for c in comparison.within_noise:
        words[c.case] = "errored" if c.errored else "within noise"
    for c in comparison.regressions:
        words[c.id] = "regressed"
    for c in comparison.improvements:
        words[c.id] = "improved"
    for c in comparison.suite:
        words[None] = "regressed" if c.direction < 0 else "improved"
    total = words.pop(None)
    return list(words.values()), total


@lru_cache(maxsize=None)
def smallest_drop_that_counts(trials, always):
    """Found by asking evalkit about one case that loses 1 of its trials, then 2, and so on."""
    return next(lost for lost in range(1, trials + 1) if evalkit_words(evalkit_comparison(
        trials, ((trials, 0),), ((trials - lost, 0),), tuple(ALWAYS[0].items()) if always else ()))[0] == ["regressed"])


def evalkit_answer(asked, thresholds):
    trials, always = asked["trials"], asked["mustAlwaysPass"]
    before, after = (tuple((c[run]["passed"], c[run]["errored"]) for c in asked["cases"]) for run in ("before", "after"))
    comparison = evalkit_comparison(trials, before, after, tuple(thresholds.items()))
    words, total = evalkit_words(comparison)
    out_of = trials * len(before)
    sums = [tuple(map(sum, zip(*run))) for run in (before, after)]
    if total is None:
        # evalkit says nothing about the total: it moved too little, or a case already says it. One case with as
        # many trials follows the same rule, so ask evalkit about that. With one trial per case, errors are failures.
        alone, _ = evalkit_words(evalkit_comparison(
            out_of, *[((p, e if trials > 1 else 0),) for p, e in sums], tuple(thresholds.items())))
        total = "silent" if alone[0] in ("regressed", "improved", "errored") else "none"
    flaky = [[0 < passed < n for passed, n in run.passes_by_case("correct").values()]
             for run in (comparison.baseline, comparison.candidate)]
    return {
        "needed": smallest_drop_that_counts(trials, always),
        "cases": [{"change": word, "flakyBefore": b, "flakyAfter": a} for word, b, a in zip(words, *flaky)],
        "total": {"change": total, "before": sums[0][0], "after": sums[1][0], "outOf": out_of,
                  "needed": smallest_drop_that_counts(out_of, always)},
        "verdict": re.search(r"^\*\*([^*]+)\.\*\*", render_comparison(comparison), flags=re.M).group(1),
    }


def test_two_runs_compare_on_the_page_as_in_evalkit(answered):
    pairs = []
    for i, (asked, answer) in enumerate(answered["compareRuns"]):
        choices = ALWAYS if asked["mustAlwaysPass"] else NOT_ALWAYS
        pairs.append((asked, answer, evalkit_answer(asked, choices[i % len(choices)])))
    assert differences(pairs) == []
    # The cases above reach everything that evalkit can say.
    said = [evalkit for _, _, evalkit in pairs]
    assert {e["verdict"] for e in said} == {"Better", "Worse", "Mixed", "Within noise", "No change"}
    assert {c["change"] for e in said for c in e["cases"]} == {
        "regressed", "improved", "within noise", "errored", "no change"}
    assert {e["total"]["change"] for e in said} == {"regressed", "improved", "errored", "silent", "none"}
