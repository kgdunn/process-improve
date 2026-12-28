"""The welcome of a first visit (``web/index.html``): each count it states must stay the app's own.

Under its promises the welcome says what stands behind an answer, in four counts. Each is written into the page, so
that a first visit shows it at once, and held here to where it comes from: a design, a source or a check that joins
the app fails here until the welcome says so. The built app is asked for its count of printed numbers too
(``tests/web/live/test_site.py``).
"""

from __future__ import annotations

import json
import re
from datetime import date

from process_improve.experiments.design_catalog import catalog_records
from tests.web._support import WEB, catalog_counts, source

#: The document the app is described from, and the same with each run of white space as one space.
FEATURES = source("FEATURES.md")
TEXT = " ".join(FEATURES.split())

#: The welcome's words, each run of white space as one space.
WELCOME = " ".join(re.search(r'<section id="welcome".*?\n  </section>', source("index.html"), re.DOTALL)[0].split())

#: A count as the welcome writes it: alone, or after "over" when it is cut to a round number.
COUNT = '<span class="welcome__count">{}</span> {}</h4>'
OVER = COUNT.format("<small>over</small> {}", "{}")


def test_the_designs_and_the_factors_it_counts_are_the_app_s(bootstrap):
    designs = len(bootstrap.DESIGNS) + len(bootstrap.MIXTURES)
    assert COUNT.format(designs, f"designs, up to {bootstrap.MAX_FACTORS} factors") in WELCOME
    assert f"**{designs} designs.**" in FEATURES, "as the document of the app's features counts them"


def test_the_experiments_and_designs_it_counts_are_the_catalog_s_cut_to_a_hundred():
    """The designs to run that the catalog lists, published or made by the library: the count its page opens on.

    The catalog also holds the facts a source prints about designs, and single samples, which are neither
    (``isDesign`` in ``web/catalog-logic.js``).
    """
    designs = [record for record in catalog_records() if record["kind"] not in ("facts", "sample")]
    listed = len(designs) // 100 * 100
    assert f"Over {listed:,} experimental designs" in source("catalog/index.html"), "as the catalog's page says"
    assert OVER.format(f"{listed:,}", "experiments and designs") in WELCOME


def test_the_printed_numbers_it_counts_are_the_catalog_s_cut_to_a_thousand():
    reproduced = catalog_counts()["totals"]["same"] // 1000 * 1000
    assert OVER.format(f"{reproduced:,}", "printed numbers reproduced") in WELCOME


def test_it_counts_no_language_model_and_the_features_say_the_same():
    assert COUNT.format(0, "language models") in WELCOME
    assert "with no language model: the same results give the same words" in TEXT


def test_the_day_of_the_last_check_is_the_day_of_the_record():
    """The day ``web/checked.json`` holds, which the page on validation gives too."""
    day = date.fromisoformat(json.loads(source("checked.json"))["checked"])
    assert f"Last checked on {day.day} {day:%B %Y}." in WELCOME


def test_the_tests_it_counts_are_the_number_the_features_give():
    tests = re.search(r"About ([\d,]+) automated tests pass before a new version is published\.", WELCOME)[1]
    assert f"Every change is checked by about {tests} automated tests" in TEXT


def test_each_fact_leads_to_a_page_of_the_app():
    links = re.findall(r'<a href="([^"]+)">[^<]+</a></li>', WELCOME.split('class="welcome__behind"')[1])
    assert len(links) == 4, "a page for each fact"
    for link in links:
        path, _, place = link.partition("#")
        assert (WEB / path / "index.html" if path.endswith("/") else WEB / path).is_file(), link
        if place:  # a part of the page of features, which names each part by its heading (features.js slug)
            headings = re.findall(r"^#{2,4} +(.+)$", FEATURES, re.MULTILINE)
            slugs = {re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", heading.lower()).strip()) for heading in headings}
            assert place in slugs
