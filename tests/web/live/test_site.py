"""What the built site says of itself, to a visitor and to a crawler, held to what the build wrote.

The welcome counts the printed numbers the library gives as their sources print them. The build takes a minute
or two to compute that record (``catalog/reproduction.json``), and no other tier has it whole, so the count is
held to it here. The files a crawler asks for are written by the build from its pages (``write_for_crawlers`` in
``scripts/build_web_app.py``): each address in the sitemap is one the site answers.
"""

from __future__ import annotations

import re


def test_the_welcome_s_count_of_printed_numbers_is_true_of_the_record_the_build_wrote(own_context, app_url):
    """ "Over" a number the record holds, and not a tenth behind it: the count only grows, and the words follow it."""
    page = own_context.new_page()
    page.goto(app_url)
    reproduced = page.evaluate(
        """async () => {
          const record = await (await fetch("catalog/reproduction.json")).json();
          return record.cases.reduce((sum, one) => sum + one.checked - one.differs.length, 0);
        }"""
    )
    shown = " ".join(page.locator("#welcome .welcome__count").first.text_content().split())
    said = int(re.fullmatch(r"over ([\d,]+)", shown)[1].replace(",", ""))
    assert said <= reproduced, "never more than the record holds"
    assert reproduced < said * 1.1, "the record has grown by a tenth: say so on the welcome (web/index.html)"


def test_each_address_in_the_sitemap_is_a_page_the_site_answers(own_context, app_url):
    """The app's own pages, and the catalog's page for each field and each book; robots.txt names the sitemap."""
    page = own_context.new_page()
    page.goto(app_url)
    found = page.evaluate(
        """async () => {
          const text = (name) => fetch(name).then((r) => (r.ok ? r.text() : ""));
          const [sitemap, robots, llms] = await Promise.all(["sitemap.xml", "robots.txt", "llms.txt"].map(text));
          const paths = [...sitemap.matchAll(/<loc>https:\\/\\/factori\\.al\\/([^<]*)<\\/loc>/g)].map((m) => m[1]);
          const answered = await Promise.all(paths.map((path) => fetch(path || "./").then((r) => r.ok)));
          return { paths, missing: paths.filter((_, i) => !answered[i]), robots, llms };
        }"""
    )
    assert found["missing"] == []
    for path in ("", "features.html", "validation.html", "catalog/", "catalog/fields/", "catalog/books/"):
        assert path in found["paths"], path
    assert sum(path.startswith("catalog/fields/") for path in found["paths"]) > 5, "a page for each field"
    assert sum(path.startswith("catalog/books/") for path in found["paths"]) > 5, "and for each book"
    assert found["robots"].endswith("Sitemap: https://factori.al/sitemap.xml\n")
    assert found["llms"].startswith("# Factorial\n\n> Factorial is the browser app of ")
