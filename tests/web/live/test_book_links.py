"""The concept map's links into the book: each lands on its term's anchor and the sentence its term quotes.

A term's link carries an anchor, which the book's tab follows, and a text fragment (``:~:text=``) that a tab of the
reader's own scrolls to and highlights. The book is edited on its own, so a label or a sentence that moves or changes
would silently leave its link at the top of a page: this opens every page the map links to and finds each anchor on
it, and each fragment's words, in order.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote


def test_every_link_into_the_book_finds_its_anchor_and_the_sentence_it_quotes(own_context: Any, app_url: str) -> None:  # noqa: ANN401
    page = own_context.new_page()
    page.goto(f"{app_url.rstrip('/')}/map/")
    page.wait_for_function("() => window.conceptMap")
    links = page.evaluate("() => window.conceptMap.data.nodes.map((n) => [n.id, window.conceptMap.bookUrl(n)])")
    pages: dict[str, tuple[str, set[str]]] = {}
    missing = []
    for term, url in links:
        address, _, fragment = url.partition("#")
        anchor, _, quoted = fragment.partition(":~:text=")
        if address not in pages:
            page.goto(address, wait_until="domcontentloaded")
            ids = page.evaluate("() => [...document.querySelectorAll('[id]')].map((e) => e.id)")
            pages[address] = (re.sub(r"\s+", " ", page.evaluate("document.body.innerText")), set(ids))
        text, ids = pages[address]
        if anchor not in ids:
            missing.append((term, anchor, address))
        if not quoted:
            continue
        words = [unquote(part) for part in quoted.split(",")]
        start = text.find(words[0])
        end = text.find(words[-1], start + len(words[0])) if len(words) == 2 else start  # the end comes after the start
        if start < 0 or end < 0:
            missing.append((term, words, address))
    assert missing == [], "each anchor, and each fragment's words, are on the page its link opens"
    assert len(links) - sum(":~:text=" not in url for _, url in links) > 0.95 * len(links), "nearly every link has one"
