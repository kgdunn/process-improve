"""``deploy/factorial/usage.py``: how factori.al is used, counted from Caddy's access log, and the counts it keeps."""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "deploy" / "factorial" / "usage.py"
BROWSER = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari"
PHONE = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1"
HEADLESS = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/141.0.0.0 Safari"
SINCE = datetime(2026, 10, 1, tzinfo=UTC)


def load():
    spec = importlib.util.spec_from_file_location("factorial_usage", SCRIPT)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


usage = load()


def logged(uri: str, agent: str = BROWSER, *, when: str = "2026-10-12T10:00", **fields) -> dict:
    """Return one request as Caddy logs it, its address already masked to the network."""
    sent = {"Referer": fields.get("referer"), "Sec-Fetch-Mode": fields.get("mode")}  # None: the browser sent none
    headers = {"User-Agent": [agent], **{name: [value] for name, value in sent.items() if value is not None}}
    ip = fields.get("ip", "203.0.113.0")
    request = {"remote_ip": ip, "client_ip": ip, "proto": "HTTP/2.0", "method": fields.get("method", "GET"),
               "host": "factori.al", "uri": uri, "headers": headers}  # fmt: skip
    ts = datetime.fromisoformat(when).replace(tzinfo=UTC).timestamp()
    return {"level": "info", "ts": ts, "logger": "http.log.access.log0", "msg": "handled request",
            "request": request, "status": fields.get("status", 200), "size": 10,
            "duration": fields.get("duration", 0.001)}  # fmt: skip


def visit(uri: str, agent: str = BROWSER, **fields) -> list[dict]:
    """Return a reader's visit as Caddy logs it: the page, then the stylesheet the reader's browser asks for."""
    sheet = {**fields, "referer": f"https://factori.al{uri.partition('?')[0]}"}
    return [logged(uri, agent, **fields), logged("/style.css", agent, **sheet)]


def day(*entries: dict, on: str = "2026-10-12"):
    days, _ = usage.tally(entries, SINCE)
    return days.get(on, usage.Day())


#: The small file the app's worker asks for as its start reaches a step, with the step its query names.
INSTALLING, READY = "/start.txt?installing", "/start.txt?ready"
#: The process-improve wheel, in the folder a build names by digest: a browser asks for it once a build.
WHEEL = "/wheels/0123456789abcdef/process_improve-2.7.0-py3-none-any.whl"
#: The archive of the app's own Python, beside the wheel: the last file a start of an earlier build asked for.
ARCHIVE = "/wheels/0123456789abcdef/bootstrap.zip"


#: What a fetch from the app's worker, from the app itself and from the multivariate page's worker says it came from.
FROM_THE_WORKER, FROM_THE_PAGE, FROM_THE_MVA_WORKER = (
    "https://factori.al/worker.js",
    "https://factori.al/",
    "https://factori.al/mva/worker.js",
)


def test_a_view_of_the_app_is_its_page_loaded_in_a_browser():
    seen = day(
        logged("/"),
        logged("/index.html", status=304),  # coming back: the page is revalidated
        logged("/?utm_source=book"),
        logged("/", method="HEAD"),
        logged("/missing", status=404),
        logged("/", status=500),
        logged("/app.js"),
    )
    assert seen.pages == {"Home": 3}


def test_a_page_the_app_fetches_for_the_copy_it_keeps_is_no_view_of_it():
    """Once a browser, the app fetches its own pages for the copy it keeps for use without a network: the browser
    says how it asked, and only a page it asked for to show is one a reader opened.
    """
    copied = ("/", "/features.html", "/technical-details-how-factorial-works.html", "/validation.html")
    seen = day(
        logged("/", mode="navigate"),
        *(logged(uri, PHONE, mode="cors", referer=FROM_THE_PAGE) for uri in copied),
        logged("/map/", ip="192.0.2.0"),  # a browser too old to say how it asked: taken to show the page
    )
    assert seen.pages == {"Home": 1, "Map": 1}
    assert len(seen.readers) == 2, "the phone opened nothing"


@pytest.mark.parametrize("address", ["//[x", "http://[x"])
def test_an_address_that_cannot_be_split_stops_no_report(address):
    """The log holds whatever a request sent, as the address asked for, as where it came from, and to the relay."""
    seen = day(
        logged(address),
        *visit("/", referer=address),
        logged("/runtime.json", referer=address),
        logged(READY, referer=address),
        logged(address, method="POST"),
    )
    assert seen.pages["Home"] == 1


def test_each_page_of_the_site_is_counted_under_its_own_name():
    seen = day(
        logged("/map/"),
        logged("/map/index.html", status=304),
        logged("/map", status=308),  # redirected to /map/, which is counted
        logged("/map/graph.json"),  # the page's data, not a page
        logged("/catalog/"),
        logged("/catalog/?q=dsd"),
        logged("/catalog/books/montgomery.html"),
        logged("/catalog/index.json"),
        logged("/mva/"),
        logged("/about.html"),  # the page's old address, served before the server redirects it
        logged("/about.html", status=301),  # redirected to the page's new address, which is counted
        logged("/technical-details-how-factorial-works.html"),
        logged("/features.html"),
        logged("/features.html", status=304),
        logged("/FEATURES.md"),  # the document the page reads, not a page
        logged("/a-page-added-later/"),
        logged("/style.css"),
        logged("/no-such-page/", status=404),
    )
    assert seen.pages == {"Map": 2, "Catalog": 3, "Multivariate": 1, "About": 2, "Features": 2, "Other": 1}
    assert seen.counts() == {
        "Home": 0, "Map": 2, "Catalog": 3, "Multivariate": 1, "About": 2, "Features": 2, "Other": 1,
        "Readers": 1, "Python": 0, "Previews": 0, "Opinion": 0, "Codes": 0, "Reviews": 0, "Rules": 0,
    }  # fmt: skip


def test_second_opinion_is_counted_by_its_page_the_codes_it_mailed_and_the_reviews_it_began():
    seen = day(
        logged("/second-opinion/"),
        logged("/second-opinion/index.html", status=304),
        logged("/second-opinion", status=308),  # redirected to /second-opinion/, which is counted
        logged("/second-opinion/examples.json"),  # the page's data, not a page
        logged("/review/"),  # its address before the move, served by a server not yet set up again
        logged("/review/", status=301),  # forwarded to /second-opinion/, which is counted there
        logged("/review/reviewer.json"),  # the relay's brief, which the relay reads from disk: no page
        logged("/api/review"),  # the page asks whether reports are taken: no step of a reader's
        logged("/api/review/code", method="POST"),
        logged("/api/review/code", method="POST", status=429),  # refused: no code was mailed
        logged("/api/review/code", HEADLESS, method="POST"),  # the deploy's own check is no reader
        logged("/api/review/start", method="POST"),
        logged("/api/review/start", method="POST", status=401),  # a wrong code: no review began
        logged("/api/review/turn", method="POST"),  # a review under way: counted when it began
        logged("/api/review/stop", method="POST"),
        logged("/second-opinion/by-rule.txt"),  # fixed rules wrote a review: no relay saw it, so its page asked
        logged("/second-opinion/by-rule.txt"),
        logged("/second-opinion/by-rule.txt", HEADLESS),  # the deploy's own check is no reader
        logged("/second-opinion/by-rule.txt", status=404),  # a copy of the site without the file
        logged("/second-opinion/by-rule.txt", method="POST", status=405),
    )
    assert seen.pages == {"Opinion": 3}
    assert seen.steps == {"Codes": 1, "Reviews": 1, "Rules": 2}
    counted = {"Opinion": 3, "Readers": 1, "Codes": 1, "Reviews": 1, "Rules": 2}
    assert {name: n for name, n in seen.counts().items() if n} == counted
    before = logged("/api/review/code", method="POST", when="2026-09-30T10:00")
    assert day(before, on="2026-09-30").steps == {}, "a day before the report's first is not counted"
    assert tuple(seen.counts()) == usage.COLUMNS, "in the order of the report's columns"


@pytest.mark.parametrize(
    "agent",
    [
        "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
        "Slackbot-LinkExpanding 1.0 (+https://api.slack.com/robots)",
        "facebookexternalhit/1.1 (+http://www.facebook.com/externalhit_uatext.php)",
        "WhatsApp/2.23.20.0",
        HEADLESS,
        "Python-urllib/3.13",
        "curl/8.5.0",
        "",
    ],
    ids=["search", "slack", "facebook", "whatsapp", "deploy-check", "deploy-wait", "curl", "none"],
)
def test_robots_previews_and_the_deploys_own_checks_are_not_readers(agent):
    seen = day(logged("/", agent), logged("/map/", agent), logged("/runtime.json", agent, referer=FROM_THE_WORKER))
    assert (sum(seen.pages.values()), seen.python, len(seen.readers)) == (0, 0, 0)


def test_readers_are_distinct_networks_and_browsers_whichever_pages_they_open():
    seen = day(
        logged("/"),
        logged("/", when="2026-10-12T15:00"),
        logged("/map/"),  # the same reader, on the map
        logged("/", PHONE),
        logged("/catalog/", ip="198.51.100.0"),
    )
    assert seen.pages == {"Home": 3, "Map": 1, "Catalog": 1}
    assert len(seen.readers) == 3


def test_python_started_is_the_app_s_worker_reading_runtime_json():
    """A build ships the app's Python in an archive kept for a year: a returning browser no longer asks for it.

    The worker reads runtime.json past every cache each time it starts Python, so that is what is counted. The app
    reads the file too, for the copy it keeps, and so does the multivariate page's worker: neither is a start here.
    """
    seen = day(
        logged("/"),
        logged("/runtime.json", referer=FROM_THE_WORKER),
        logged("/runtime.json", PHONE, referer=FROM_THE_WORKER),
        logged("/runtime.json", HEADLESS, referer=FROM_THE_WORKER),  # the deploy's own check
        logged("/runtime.json", referer=FROM_THE_PAGE),
        logged("/runtime.json", referer=FROM_THE_MVA_WORKER),
        logged("/runtime.json"),  # no Referer at all: not the worker
        logged("/bootstrap.py", referer=FROM_THE_WORKER),  # an older build's worker read this too, after runtime.json
        logged(ARCHIVE, referer=FROM_THE_WORKER),
    )
    assert seen.python == 2


def at(seconds: float, hour: int = 10) -> str:
    """Name the moment ``seconds`` after an hour of 12 October 2026, as :func:`logged` reads it."""
    return f"2026-10-12T{hour:02}:{int(seconds // 60):02}:{seconds % 60:06.3f}"


def started(*moments: float, hour: int = 10, wheel: bool = False, **fields) -> list[dict]:
    """Return a start as the log holds it, by the seconds after ``hour`` of its four moments: the app's page asked
    for, then the three requests of its worker, which are runtime.json as it starts and the small file as
    process-improve is next and as Python is ready. Two moments stand for the first and the last: the worker's
    requests are then at those two. The wheel is asked for where the browser had to download it. Pyodide, from
    jsDelivr, is not in this log.
    """
    if len(moments) == 2:  # the first and the last
        moments = (moments[0], moments[0], moments[1], moments[1])
    opened, worker, installing, ready = moments
    marks = {**fields, "referer": FROM_THE_WORKER, "duration": 0}
    return [
        logged("/", when=at(opened, hour), **{"duration": 0, **fields}),
        logged("/runtime.json", when=at(worker, hour), **marks),
        logged(INSTALLING, when=at(installing, hour), **marks),
        *([logged(WHEEL, when=at(installing, hour), **marks)] if wheel else []),
        logged(READY, when=at(ready, hour), **marks),
    ]


def totals(seen) -> dict[str, list[float]]:
    """Return the seconds from opening the app to Python ready of each start a day timed, by kind of start."""
    return {kind: [round(sum(parts), 3) for parts in starts] for kind, starts in seen.starts.items()}


def parts(seen) -> dict[str, list[tuple[float, ...]]]:
    """Return the three parts of each start a day timed, in seconds, by kind of start."""
    return {kind: [tuple(round(part, 3) for part in each) for each in starts] for kind, starts in seen.starts.items()}


def test_a_start_is_timed_from_when_the_app_began_to_load_to_when_its_worker_said_python_was_ready():
    # A line is written when its response ended: the page's half a second after it was asked for, at 10:00:00.5.
    seen = day(*started(0.5, 8, duration=0.5))
    assert totals(seen) == {"Returning": [8]}, "a start that downloads nothing is timed"


def test_a_start_splits_into_the_page_pyodide_and_process_improve():
    seen = day(
        *started(0, 1, 7, 8),
        logged("/runtime.json", when=at(2), referer=FROM_THE_PAGE),  # the page's own reading, for its copy: no mark
    )
    assert parts(seen) == {"Returning": [(1, 6, 1)]}


def test_each_moment_of_a_start_is_when_its_request_began():
    seen = day(
        logged("/", when=at(0.5), duration=0.5),
        logged("/runtime.json", when=at(1.2), referer=FROM_THE_WORKER, duration=0.2),
        logged(INSTALLING, when=at(7.3), referer=FROM_THE_WORKER, duration=0.3),
        logged(READY, when=at(8.4), referer=FROM_THE_WORKER, duration=0.4),
    )
    assert parts(seen) == {"Returning": [(1, 6, 1)]}


def test_a_start_is_a_first_visit_one_after_a_deploy_or_returning_by_what_the_browser_downloaded():
    """The wheel is downloaded once a build. With it, a reader who had opened the app before is back after a deploy,
    and any other is on a first visit.
    """
    before = "2026-09-20T10:00"  # before the period the report covers, in the log all the same
    seen = day(
        logged("/", ip="198.51.100.0", when=before),  # an earlier build's start: no request of the worker's is timed
        *started(0, 9, wheel=True),
        *started(30, 42, wheel=True, agent=PHONE),  # another reader's first
        *started(0, 2, hour=11),  # all of it kept: nothing to download
        *started(0, 5, hour=15, wheel=True),  # a new build's wheel: Pyodide is kept
        *started(0, 3, hour=16, ip="192.0.2.0"),  # a reader not seen before, whose browser has it all
        *started(0, 6, hour=17, ip="198.51.100.0", wheel=True),  # known by an opening before the period
    )
    assert totals(seen) == {"First visit": [9, 12], "Returning": [2, 3], "After a deploy": [5, 6]}


def test_a_start_is_not_timed_without_an_opening_before_it_or_long_after_it():
    seen = day(
        logged(READY, when=at(0, hour=9), referer=FROM_THE_WORKER),  # no opening of the app before it
        *started(0, 601),  # the page was left open for more than 10 minutes
        *started(0, 8, hour=11, agent=HEADLESS),  # the deploy's own check
        logged("/map/", when=at(0, hour=12)),  # a page that is not the app starts no Python
        *started(0, 5, hour=12)[1:],
    )
    assert totals(seen) == {}


def test_a_start_is_timed_once_and_python_started_again_is_not():
    """An opening is timed by the first start after it. The reader can stop Python, which starts it again: that is
    no time from opening the app.
    """
    seen = day(
        *started(0, 8),
        logged("/", when=at(9), mode="cors", referer=FROM_THE_PAGE),  # the app, fetched for the copy it keeps
        *started(120, 133)[1:],  # the worker, started again two minutes on
    )
    assert totals(seen) == {"Returning": [8]}


@pytest.mark.parametrize("referer", [FROM_THE_PAGE, FROM_THE_MVA_WORKER, None])
@pytest.mark.parametrize("uri", ["/runtime.json", INSTALLING, READY])
def test_a_start_is_timed_by_the_app_s_worker_alone(uri, referer):
    """The page, another page's worker or a curious reader can ask for the same files: none of them marks a start,
    so a start with one of its worker's three requests from elsewhere is not whole.
    """
    start = [
        logged("/", when=at(0)),
        logged("/runtime.json", when=at(1), referer=FROM_THE_WORKER),
        logged(INSTALLING, when=at(7), referer=FROM_THE_WORKER),
        logged(READY, when=at(8), referer=FROM_THE_WORKER),
    ]
    assert totals(day(*start)) == {"Returning": [8]}
    elsewhere = [{**entry, "request": {**entry["request"]}} for entry in start]
    there = next(entry["request"] for entry in elsewhere if entry["request"]["uri"] == uri)
    there["headers"] = {"User-Agent": [BROWSER], **({"Referer": [referer]} if referer else {})}
    assert totals(day(*elsewhere)) == {}


def test_a_request_that_names_no_step_or_was_not_answered_marks_nothing():
    seen = day(
        logged("/", when=at(0)),
        logged("/runtime.json", when=at(1), referer=FROM_THE_WORKER),
        logged(INSTALLING, when=at(2), referer=FROM_THE_WORKER, status=404),  # a site without the file
        logged("/start.txt", when=at(3), referer=FROM_THE_WORKER),  # no step named
        logged(f"{INSTALLING}&again", when=at(4), referer=FROM_THE_WORKER),  # not a step the worker names
        logged(INSTALLING, when=at(5), referer=FROM_THE_WORKER, method="HEAD"),
        logged(WHEEL, when=at(6), referer=FROM_THE_PAGE),  # the wheel, asked for by the page: no download of a start
        logged(INSTALLING, when=at(7), referer=FROM_THE_WORKER),
        logged(READY, when=at(8), referer=FROM_THE_WORKER),
    )
    assert parts(seen) == {"Returning": [(1, 6, 1)]}


@pytest.mark.parametrize("missing", ["/runtime.json", INSTALLING])
def test_a_start_the_log_does_not_hold_whole_is_not_timed(missing):
    seen = day(*(entry for entry in started(0, 1, 7, 8) if entry["request"]["uri"] != missing))
    assert totals(seen) == {}


def test_a_start_whose_moments_are_out_of_order_is_not_timed():
    seen = day(*started(5, 1, 7, 8))  # the worker's first request began before the page was asked for
    assert totals(seen) == {}


def test_two_starts_at_once_from_one_network_and_browser_are_not_timed():
    """Two tabs, or a class behind one address, are one reader to the log: it cannot tell whose request is whose."""
    one, other = started(0, 1, 7, 8), started(0.5, 1.5, 7.5, 8.5)
    in_turn = sorted([*one, *other], key=lambda entry: entry["ts"])
    assert totals(day(*in_turn)) == {}
    assert totals(day(*one, *other)) == {"Returning": [8, 8]}, "one after the other, each is timed"


def test_an_opening_again_starts_the_time_again():
    seen = day(
        *started(0, 1, 3, 20)[:3],  # the reader reloads the page before Python is ready
        *started(4, 5, 7, 9),
    )
    assert parts(seen) == {"Returning": [(1, 2, 2)]}


def test_a_start_of_a_build_that_asked_for_no_such_file_is_not_timed():
    """Before 11 December 2026 the worker's last request was for the archive of the app's own Python, and only a
    browser that had not kept it asked: the log holds no end of such a start.
    """
    seen = day(
        logged("/", when=at(0)),
        logged("/runtime.json", when=at(1), referer=FROM_THE_WORKER),
        logged(WHEEL, when=at(6), referer=FROM_THE_WORKER),
        logged(ARCHIVE, when=at(7), referer=FROM_THE_WORKER),
    )
    assert totals(seen) == {}


def test_the_app_s_worker_asks_for_the_file_and_names_the_steps_the_report_reads():
    web = Path(__file__).resolve().parents[2] / "web"
    worker, boot = ((web / name).read_text(encoding="utf-8") for name in ("worker.js", "python-boot.js"))
    assert (web / usage.START.lstrip("/")).is_file()
    assert f'fetch(`${{new URL("{usage.START.lstrip("/")}", here)}}?${{step}}`, {{ cache: "no-store" }})' in worker
    assert f'mark("{usage.INSTALLING}");' in boot, "as process-improve is next"
    assert "startPython(here, say, { mark })" in worker, "which the app's worker alone marks"
    assert f'mark("{usage.READY}");' in worker


def test_the_report_gives_the_median_start_the_time_9_in_10_took_no_longer_than_and_the_median_of_each_part():
    first_visits = [8, 4, 6, 30, 10]  # seconds, a reader each; 9 in 10 of five is the fifth fastest, the slowest
    entries = [
        entry
        for n, seconds in enumerate(first_visits)
        for entry in started(0, 1, seconds - 2, seconds, ip=f"198.51.100.{n}", wheel=True)
    ]
    entries += started(0, 1, 4, 5, hour=11, ip="198.51.100.0", wheel=True)  # a new build
    entries += started(0, 1, 1.5, 2, hour=12, ip="198.51.100.0")  # two with nothing to download
    entries += started(0, 2, 2.5, 3, hour=13, ip="198.51.100.1")
    days, referrers = usage.tally(entries, SINCE)
    lines = usage.report(days, {}, referrers, date(2026, 10, 10), date(2026, 10, 12)).splitlines()
    assert lines[-10:] == [
        "",
        "From opening the app to Python ready:",
        "  First visit     median 8.0 s, 9 in 10 within 30.0 s, of 5",
        "  After a deploy  median 5.0 s, 9 in 10 within 5.0 s, of 1",
        "  Returning       median 2.5 s, 9 in 10 within 3.0 s, of 2",
        "",
        "Where the time went, the median of each part (medians, so they need not add up to the one above):",
        "  First visit     page 1.0 s, Pyodide 5.0 s, process-improve 2.0 s",
        "  After a deploy  page 1.0 s, Pyodide 3.0 s, process-improve 1.0 s",
        "  Returning       page 1.5 s, Pyodide 0.5 s, process-improve 0.5 s",
    ]


def test_the_report_says_nothing_of_starts_where_the_log_timed_none():
    days, referrers = usage.tally([logged("/")], SINCE)
    assert "Python ready" not in usage.report(days, {}, referrers, date(2026, 10, 12), date(2026, 10, 12))


def test_a_link_card_fetched_by_a_chat_or_social_site_is_a_preview():
    seen = day(
        logged("/og-card.png", "Slackbot-LinkExpanding 1.0 (+https://api.slack.com/robots)"),
        logged("/og-card.png", "Twitterbot/1.0"),
        logged("/og-card.png", "LinkedInBot/1.0 (compatible; Mozilla/5.0; Apache-HttpClient +http://www.linkedin.com)"),
        logged("/og-card.png"),  # a reader opening the image is neither a preview nor a page
    )
    assert (seen.previews, sum(seen.pages.values())) == (3, 0)


def test_readers_name_the_sites_they_came_from_but_not_factori_al_itself():
    _, referrers = usage.tally(
        [
            *visit("/", referer="https://learnche.org/pid/design-analysis-experiments/index"),
            *visit("/map/", PHONE, referer="https://learnche.org/pid/contents"),
            *visit("/", referer="https://github.com/kgdunn/process-improve"),
            *visit("/", referer="https://factori.al/"),
            *visit("/catalog/", referer="https://www.factori.al/"),
            *visit("/"),
        ],
        SINCE,
    )
    assert dict(referrers) == {"learnche.org": 2, "github.com": 1}


def test_a_robot_that_names_a_site_to_be_listed_is_not_where_a_reader_came_from():
    """Referrer spam: a robot asks for a page alone, with a made-up Referer, to be listed in reports like this one.

    A reader's browser goes on to ask for the page's stylesheet and scripts, so only such a visit says where it
    came from. The robot's page views are counted as before: it is the list of places that it is kept out of.
    """
    robot = {"ip": "198.51.100.0"}
    spam = [
        logged("/", referer="https://growyoursitetraffic.shop/", **robot),
        logged("/?ref=linkedin", **robot),
        logged("/favicon.svg", **robot),  # an icon is not a stylesheet or a script
    ]
    days, referrers = usage.tally([*spam, *visit("/", PHONE, referer="https://learnche.org/pid/contents")], SINCE)
    assert dict(referrers) == {"learnche.org": 1}
    assert days["2026-10-12"].pages["Home"] == 3


def test_a_reader_is_known_by_a_stylesheet_or_a_script_its_own_browser_asks_for():
    """Whenever in the period it is asked for, a script as well as a stylesheet; another reader's does not count."""
    entries = [
        logged("/map/", when="2026-10-12T10:00:00", referer="https://github.com/kgdunn/process-improve"),
        logged("/map.js", when="2026-10-12T10:00:02", referer="https://factori.al/map/"),
        logged("/", ip="198.51.100.0", referer="https://newsmarketing.cyou/"),
        logged("/style.css", PHONE, ip="198.51.100.0"),  # another browser on the robot's network
        logged("/app.js", "Googlebot/2.1", ip="198.51.100.0"),  # and a robot that says it is one
    ]
    _, referrers = usage.tally(entries, SINCE)
    assert dict(referrers) == {"github.com": 1}


def test_a_tagged_link_is_counted_by_its_tag_on_whichever_page_it_opens():
    """A link says where it was posted (?ref=linkedin), which an app's own browser, sending no Referer, cannot."""
    _, referrers = usage.tally(
        [
            *visit("/?ref=linkedin"),
            *visit("/?example=worked&ref=LinkedIn", PHONE),
            *visit("/features.html?ref=linkedin"),
            *visit("/?ref=newsletter", referer="https://mail.example.com/inbox"),  # by its tag alone, counted once
            *visit("/", referer="https://www.linkedin.com/feed/"),
            *visit("/about.html", referer="https://factori.al/?ref=linkedin"),  # a page opened from the app after
            *visit("/?ref=linkedin", "Googlebot/2.1"),
        ],
        SINCE,
    )
    assert dict(referrers) == {"?ref=linkedin": 3, "?ref=newsletter": 1, "www.linkedin.com": 1}


def test_the_app_drops_from_its_address_the_parameter_the_report_reads():
    app = (Path(__file__).resolve().parents[2] / "web" / "campaign.js").read_text(encoding="utf-8")
    assert f'export const REF_PARAM = "{usage.REF}";' in app


@pytest.mark.parametrize(
    "tag",
    ["", "two%20words", "%1b%5B31mred", "-dash-first", "a" * 25, "caf%C3%A9", "a/b", "<b>"],
    ids=["none", "a space", "an escape", "a dash first", "too long", "an accent", "a path", "markup"],
)
def test_a_tag_that_is_no_short_plain_word_is_not_counted(tag):
    """The log holds whatever a request sent and the report prints it, so a tag is letters, digits, - and _."""
    _, alone = usage.tally(visit(f"/?ref={tag}"), SINCE)
    _, linked = usage.tally(visit(f"/?ref={tag}", referer="https://learnche.org/pid/contents"), SINCE)
    assert (dict(alone), dict(linked)) == ({}, {"learnche.org": 1}), "the view is still a view, from the site it names"


def test_the_longest_tag_fits_the_reports_column():
    _, referrers = usage.tally([*visit(f"/?ref={'a' * 24}"), *visit("/?ref=q4_2026-launch")], SINCE)
    assert dict(referrers) == {f"?ref={'a' * 24}": 1, "?ref=q4_2026-launch": 1}
    days, _ = three_days()
    rows = usage.report(days, {}, referrers, date(2026, 10, 10), date(2026, 10, 12)).splitlines()
    assert rows[-2:] == [f"  ?ref={'a' * 24}       1", "  ?ref=q4_2026-launch                 1"]


def test_requests_before_the_period_are_left_out():
    days, _ = usage.tally([logged("/", when="2026-09-30T23:59"), logged("/", when="2026-10-01T00:00")], SINCE)
    assert {name: d.pages["Home"] for name, d in days.items()} == {"2026-10-01": 1}


def three_days():
    return usage.tally(
        [
            *visit("/", when="2026-10-11T09:00", referer="https://learnche.org/pid/contents"),
            logged("/runtime.json", when="2026-10-11T09:01", referer=FROM_THE_WORKER),
            logged("/", when="2026-10-12T09:00"),  # the same reader the next day
            logged("/", PHONE, when="2026-10-12T10:00"),
            logged("/map/", PHONE, when="2026-10-12T10:05"),  # the same reader, on the map
        ],
        SINCE,
    )


HEAD = (
    "Day         Home  Map  Catalog  Multivariate  About  Features  Other  Readers  Python  Previews  Opinion  Codes"
    "  Reviews  Rules"
)
#: A row's last four columns, Second opinion's, on a day that nothing touched it.
QUIET = "        0      0        0      0"


def test_the_report_has_a_row_for_every_day_the_periods_totals_and_a_bar_a_day_for_each_page():
    days, referrers = three_days()
    assert usage.report(days, {}, referrers, date(2026, 10, 10), date(2026, 10, 12)).splitlines() == [
        "factori.al, 2026-10-10 to 2026-10-12 (UTC), a row a day",
        "",
        HEAD,
        "2026-10-10     0    0        0             0      0         0      0        0       0         0" + QUIET,
        "2026-10-11     1    0        0             0      0         0      0        1       1         0" + QUIET,
        "2026-10-12     2    1        0             0      0         0      0        2       0         0" + QUIET,
        "All            3    1        0             0      0         0      0      1.0       1         0" + QUIET,
        "",
        "Readers are distinct networks and browsers in a day: approximate. Over several days, the average a day.",
        "",
        "Each page over the period, a bar a day:",
        "  Home           ▄█",
        "  Map             █",
        "  Catalog",
        "  Multivariate",
        "  About",
        "  Features",
        "  Other",
        "  Opinion",
        "  Readers        ▄█",
        "",
        "Where readers came from",
        "  learnche.org                        1",
    ]


@pytest.mark.parametrize(
    ("by", "first", "rows", "readers"),
    [
        ("week", "2026-10-05", [["2026-10-05", "1"], ["2026-10-12*", "2"], ["All", "3"]], ["0.1", "2.0", "0.4"]),
        ("month", "2026-10-01", [["2026-10*", "3"], ["All", "3"]], ["0.2", "0.2"]),
    ],
)
def test_a_row_a_week_or_a_month_sums_the_pages_and_gives_the_readers_a_day(by, first, rows, readers):
    """A period of weeks or months starts with a whole one; the one still going is marked, so a short row reads so."""
    days, referrers = three_days()
    lines = usage.report(days, {}, referrers, date(2026, 10, 10), date(2026, 10, 12), by).splitlines()
    assert lines[0] == f"factori.al, {first} to 2026-10-12 (UTC), a row a {by}"
    assert lines[2].startswith({"week": "Week of", "month": "Month"}[by])
    table = lines[3 : 3 + len(rows)]
    assert [line.split()[:2] for line in table] == rows, "the pages summed: here, Home"
    at = usage.COLUMNS.index("Readers") - len(usage.COLUMNS)
    assert [line.split()[at] for line in table] == readers, "the readers an average a day"
    assert f"* The {by} so far, to 2026-10-12." in lines
    assert (f"Each page over the period, a bar a {by}:" in lines) == (len(rows) > 2), "bars where there are rows"


def test_a_week_or_a_month_that_is_over_is_not_marked():
    days, referrers = three_days()
    lines = usage.report(days, {}, referrers, date(2026, 10, 5), date(2026, 10, 11), "week").splitlines()
    assert [line.split()[0] for line in lines[3:5]] == ["2026-10-05", "All"]
    assert not any(line.startswith("*") for line in lines)
    assert "so far" not in usage.report(days, {}, referrers, date(2026, 10, 12), date(2026, 10, 12)), "a day is a day"


def test_bars_run_from_a_blank_for_none_to_the_tallest_for_the_most():
    assert usage.bars([0, 1, 4, 8]) == " ▁▄█"
    assert usage.bars([0, 0]) == "  "
    assert usage.bars([0.1, 100]) == "▁█", "anything at all shows"


def test_the_finished_days_are_kept_once_and_today_is_not(tmp_path):
    days, _ = three_days()
    kept = tmp_path / "usage.csv"
    assert usage.keep(kept, days, date(2026, 10, 12)) == ["2026-10-11"]
    assert kept.read_text(encoding="utf-8").splitlines() == [
        "Day,Home,Map,Catalog,Multivariate,About,Features,Other,Readers,Python,Previews,Opinion,Codes,Reviews,Rules",
        "2026-10-11,1,0,0,0,0,0,0,1,1,0,0,0,0,0",
    ]
    assert usage.keep(kept, days, date(2026, 10, 13)) == ["2026-10-12"]
    forgotten = {"2026-10-12": usage.Day()}  # the log has since forgotten most of the day
    assert usage.keep(kept, forgotten, date(2026, 10, 20)) == []
    assert usage.kept(kept)["2026-10-12"]["Home"] == 2, "a day kept is the whole day, never written again"
    assert not (tmp_path / "usage.csv.part").exists()


def test_a_column_the_file_lacks_counts_nothing_and_is_added_when_the_file_is_next_written(tmp_path):
    kept = tmp_path / "usage.csv"
    kept.write_text("Day,Home,Readers\n2026-09-01,7,3\n", encoding="utf-8")
    assert usage.kept(kept)["2026-09-01"] == {name: {"Home": 7, "Readers": 3}.get(name, 0) for name in usage.COLUMNS}
    days, _ = three_days()
    usage.keep(kept, days, date(2026, 10, 12))
    assert kept.read_text(encoding="utf-8").splitlines()[:2] == [
        "Day,Home,Map,Catalog,Multivariate,About,Features,Other,Readers,Python,Previews,Opinion,Codes,Reviews,Rules",
        "2026-09-01,7,0,0,0,0,0,0,3,0,0,0,0,0,0",
    ]


def test_the_report_reads_the_kept_counts_for_the_days_the_log_no_longer_holds(tmp_path):
    days, referrers = three_days()
    keeps = {"2026-10-10": {**dict.fromkeys(usage.COLUMNS, 0), "Home": 9, "Map": 4, "Readers": 5}}
    keeps["2026-10-11"] = {**dict.fromkeys(usage.COLUMNS, 0), "Home": 1, "Readers": 1, "Python": 1}
    lines = usage.report(days, keeps, referrers, date(2026, 10, 10), date(2026, 10, 12)).splitlines()
    assert lines[3:6] == [
        "2026-10-10     9    4        0             0      0         0      0        5       0         0" + QUIET,
        "2026-10-11     1    0        0             0      0         0      0        1       1         0" + QUIET,
        "2026-10-12     2    1        0             0      0         0      0        2       0         0" + QUIET,
    ]


def test_keep_adds_the_finished_days_and_says_nothing_and_the_report_reads_them(tmp_path, capsys):
    log = tmp_path / "factorial-access.log"
    kept = tmp_path / "kept" / "usage.csv"
    yesterday = (datetime.now(UTC) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M")
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M")
    log.write_text(
        "".join(json.dumps(logged(path, when=when)) + "\n" for path, when in (("/", yesterday), ("/map/", now))),
        encoding="utf-8",
    )
    paths = ["--log", str(tmp_path / "factorial-access*.log*"), "--kept", str(kept)]
    assert usage.main([*paths, "--keep"]) == 0
    assert capsys.readouterr().out == ""
    assert list(usage.kept(kept)) == [yesterday[:10]], "the finished day, and not today"
    log.write_text("", encoding="utf-8")  # the log forgets
    assert usage.main([*paths, "--days", "2"]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines()[3:5]]
    assert [row[:3] for row in rows] == [[yesterday[:10], "1", "0"], [now[:10], "0", "0"]]


def test_the_report_reads_the_live_log_and_the_rolled_ones_gzipped(tmp_path, capsys):
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M")
    (tmp_path / "factorial-access.log").write_text(
        json.dumps(logged("/", when=now)) + "\n" + '{"cut short by a rotation', encoding="utf-8"
    )
    with gzip.open(tmp_path / "factorial-access-2026-10-01T00-00-00.000.log.gz", "wt", encoding="utf-8") as rolled:
        rolled.write(json.dumps(logged("/", PHONE, when=now)) + "\n")
    (tmp_path / "other-site.log").write_text(json.dumps(logged("/", when=now)) + "\n", encoding="utf-8")
    log = ["--log", str(tmp_path / "factorial-access*.log*"), "--kept", str(tmp_path / "none.csv")]
    assert usage.main([*log, "--days", "1"]) == 0
    others = ["0"] * (len(usage.PAGES) - 2)  # every page but Home, and Second opinion, which stands last
    last = ["0"] * (2 + len(usage.FUNNEL))  # Python and Previews, then Second opinion's columns
    assert capsys.readouterr().out.splitlines()[4].split() == ["All", "2", *others, "2", *last]


def test_the_report_says_when_no_log_matches(tmp_path, capsys):
    assert usage.main(["--log", str(tmp_path / "factorial-access*.log*")]) == 1
    assert "no log files match" in capsys.readouterr().err


# --------------------------------------------------------------------------- the public file
NOW = datetime(2026, 10, 12, 10, 30, tzinfo=UTC)


def write_log(path: Path, *entries: dict, written: datetime = NOW) -> Path:
    """Write the entries as a log file, last written at ``written``, and return its path."""
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
    os.utime(path, (written.timestamp(), written.timestamp()))
    return path


def test_the_public_file_holds_the_readers_of_each_day_kept_and_logged_and_nothing_else(tmp_path):
    """The footer draws it: the kept days, then yesterday from the log, then the last 24 hours, as numbers alone."""
    kept = tmp_path / "usage.csv"
    kept.write_text("Day,Home,Readers\n2026-10-08,9,5\n2026-10-09,12,7\n", encoding="utf-8")
    log = write_log(
        tmp_path / "factorial-access.log",
        logged("/", when="2026-10-11T09:00"),
        logged("/map/", PHONE, when="2026-10-11T21:00"),
        logged("/", when="2026-10-12T08:00"),
        logged("/", HEADLESS, when="2026-10-12T08:05"),  # the deploy's own check is no reader
    )
    public = tmp_path / "public" / "usage.json"
    written = usage.publish(public, [log], kept, NOW)
    assert written == {
        "updated": "2026-10-12T10:30:00Z",
        "days": [["2026-10-08", 5], ["2026-10-09", 7], ["2026-10-10", 0], ["2026-10-11", 2]],  # none before the first
        "last_24_hours": 2,  # since 2026-10-11T10:30: the phone at 21:00, and the browser this morning, not at 09:00
    }
    assert json.loads(public.read_text(encoding="utf-8")) == written
    if os.name == "posix":  # the server's: Windows keeps no such mode
        assert public.stat().st_mode & 0o777 == 0o644, "Caddy reads it as another user"
    assert not public.with_name("usage.json.part").exists()


def test_the_public_file_reads_the_log_from_the_first_day_not_kept_and_no_rolled_file_before_it(tmp_path):
    """An hourly run reads a day or two of the log, not a year of it: a kept day is never counted again."""
    kept = tmp_path / "usage.csv"
    kept.write_text("Day,Readers\n2026-10-09,7\n", encoding="utf-8")
    log = write_log(
        tmp_path / "factorial-access.log",
        logged("/", when="2026-10-09T10:00"),  # a kept day, which the file says
        logged("/", when="2026-10-10T10:00"),  # not kept: the daily job did not run
        logged("/", when="2026-10-12T10:00"),
    )
    # A rolled file last written before the first day read: never opened, whatever it holds.
    rolled = write_log(tmp_path / "factorial-access-old.log", logged("/", PHONE, when="2026-10-12T09:00"),
                       written=datetime(2026, 10, 5, tzinfo=UTC))  # fmt: skip
    assert usage.written_since([log, rolled], datetime(2026, 10, 10, tzinfo=UTC)) == [log]
    written = usage.publish(tmp_path / "usage.json", [log, rolled], kept, NOW)
    assert written["days"] == [["2026-10-09", 7], ["2026-10-10", 1], ["2026-10-11", 0]]
    assert written["last_24_hours"] == 1


def test_the_public_file_holds_ninety_days_at_most(tmp_path):
    kept = tmp_path / "usage.csv"
    first = NOW.date() - timedelta(days=200)
    rows = "".join(f"{(first + timedelta(days=i)).isoformat()},{i}\n" for i in range(199))
    kept.write_text("Day,Readers\n" + rows, encoding="utf-8")
    log = write_log(tmp_path / "factorial-access.log", logged("/", when="2026-10-12T09:00"))
    days = usage.publish(tmp_path / "usage.json", [log], kept, NOW)["days"]
    assert len(days) == usage.PUBLIC_DAYS
    assert days[0][0] == (NOW.date() - timedelta(days=usage.PUBLIC_DAYS)).isoformat()
    assert days[-1] == ["2026-10-11", 0], "yesterday, the last finished day: neither kept nor in the log"


def test_public_writes_the_file_and_prints_nothing(tmp_path, capsys):
    write_log(tmp_path / "factorial-access.log", logged("/", when=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M")),
              written=datetime.now(UTC))  # fmt: skip
    public = tmp_path / "usage.json"
    paths = ["--log", str(tmp_path / "factorial-access*.log*"), "--kept", str(tmp_path / "none.csv")]
    assert usage.main([*paths, "--public", str(public)]) == 0
    assert capsys.readouterr().out == ""
    written = json.loads(public.read_text(encoding="utf-8"))
    assert (written["days"], written["last_24_hours"]) == ([], 1), "no finished day yet, and one reader today"


def test_the_hourly_job_writes_the_file_caddy_serves():
    here = SCRIPT.parent
    job = (here / "usage-hourly.sh").read_text(encoding="utf-8")
    assert "exec /usr/local/bin/factorial-usage --public /var/lib/factorial/public/usage.json" in job
    caddy = (here / "factorial.caddy").read_text(encoding="utf-8")
    assert "handle /usage.json {\n\t\troot * /var/lib/factorial/public\n\t\tfile_server\n\t}" in caddy
    setup = (here / "setup.sh").read_text(encoding="utf-8")
    # run-parts runs only what may be run: setup.sh installs it so, whatever mode a checkout gave it.
    assert 'install -o root -g root -m 755 "$here/usage-hourly.sh" /etc/cron.hourly/factorial-usage-public' in setup
