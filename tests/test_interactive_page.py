"""docs/how-it-works.html says what evalkit does, stands alone, and loads nothing.

These tests read the page with the standard library.
"""
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from evalkit import load_evals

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
        "eggs-input": eggs.example.input,
        "eggs-expected": eggs.example.expected,
        "eggs-output": eggs.output,
        "eggs-item": f"{eggs.scores['item'].value:g}, {passed[eggs.scores['item'].passed]}",
        "eggs-format": f"{eggs.scores['format'].value:g}, {passed[eggs.scores['format'].passed]}",
        "eggs-average": f"{eggs.case_score:g}",
        "eggs-verdict": passed[eggs.passed],
    }.items())
