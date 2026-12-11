#!/usr/bin/python3 -I
"""Count how factori.al is used, from Caddy's access log: no cookies, no tracking script, no database.

The log has one line per request, written with the reader's address cut to its network
(``factorial.caddy``), and kept for 366 days. From it, for each day (UTC), the report counts:

    pages      each page loaded in a browser: the app (Home), the concept map (Map), the pages
               of the design catalog (Catalog), the multivariate page, About, the list of what
               Factorial does (Features), Second opinion (Opinion), and any other page
    readers    distinct networks and browsers among them: approximate, since one network can
               hold many readers and one reader can move between networks
    python     Python started in the app: its worker reads runtime.json, past every cache, as it
               starts
    previews   the link card fetched by a chat or a social site, to show a link to the app
    codes      codes that Second opinion mailed: a reader gave an address to have a report reviewed
    reviews    reviews that Second opinion began: how each ended is in the relay's journal
    rules      reviews that fixed rules wrote from a table of runs, in the reader's browser: no relay sees one,
               so its page asks for one small file as the review ends

Under the table it says how long Python took to start, from opening the app to Python ready: on a reader's first
visit, on their first after a deploy, and on any other, apart. As it starts Python, the app's worker asks for one
small file at two steps, which is how the log holds the end of a start, and of one that downloads nothing its
middle. Each start is split at the worker's requests: opening the page to the worker's start, Pyodide and its
packages, and process-improve with the page's own Python. A start is timed where the log holds it whole and alone:
two that overlap from one network and browser cannot be told apart, and are left out.

Then it lists where readers came from: the site that linked here, or the tag a link
carried. A link posted somewhere can name the place, as ``https://factori.al/?ref=linkedin``,
which counts its visits apart even when the browser names no site, as an app's own browser
often does not. A tag is a word for a place, never for a person: the report counts visits.
A place is listed only for a reader whose browser went on to ask for the page's stylesheet or
scripts. A robot that sends a made-up Referer, to be listed in reports like this one, asks for
the page alone.

Robots, link-preview fetchers and the deploy's own checks (headless Chromium, Python's urllib)
are not readers. Run it on the server, as a user that can read the log:

    sudo factorial-usage                        # the last 28 days, a row a day
    sudo factorial-usage --days 366 --by month  # a year, a row a month

The log forgets a day after 366 days, so ``--keep`` adds each finished day's counts, and nothing
else, to a file of its own (``/var/lib/factorial/usage.csv``). A daily job that ``setup.sh``
installs runs it, and the report reads the file for the days the log no longer holds.

``--public FILE`` writes the readers of each of the last 90 finished days and of the last 24 hours,
and nothing else, as JSON: the footer of every page of factori.al draws them, as a line whose last
point is the last 24 hours, with that count beside it. An hourly job that ``setup.sh`` installs
writes ``/var/lib/factorial/public/usage.json``, which Caddy serves as ``https://factori.al/usage.json``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlsplit

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from urllib.parse import SplitResult

LOGS = "/var/log/caddy/factorial-access*.log*"
#: Each finished day's counts, kept after the log forgets the day.
KEPT = "/var/lib/factorial/usage.csv"
#: How many days the public file holds: the footer's line draws them all.
PUBLIC_DAYS = 90
SITE = "factori.al"
#: The site's pages, in the order the report lists them, each by the paths it is served at. The design catalog is
#: every page under /catalog/; a page no name claims is counted as Other. factori.al/map is redirected to
#: factori.al/map/, so it is not counted twice.
PAGES = {
    "Home": {"/", "/index.html"},
    "Map": {"/map/", "/map/index.html"},
    "Catalog": set(),
    "Multivariate": {"/mva/", "/mva/index.html"},
    "About": {"/technical-details-how-factorial-works.html", "/about.html"},
    "Features": {"/features.html"},
    # /review/ is its address before 11 December 2026: the server forwards it, so a line is counted only if no
    # redirect answered it (a server set up before the move).
    "Opinion": {"/second-opinion/", "/second-opinion/index.html", "/review/", "/review/index.html"},
    "Other": set(),
}
#: A reader's way through Second opinion, after its page: the steps of its relay that the log holds, each by the
#: column that counts the times it was answered. With the page's column they say where readers leave: the page
#: opened, a code asked for, a review begun. The log holds no body, so no address and no report.
#: A review that fixed rules write reaches no relay: as it ends, its page asks for BY_RULE past every cache, so the
#: log holds one line for the review. The request holds nothing of the reader's table.
BY_RULE = "/second-opinion/by-rule.txt"
STEPS = {"/api/review/code": "Codes", "/api/review/start": "Reviews", BY_RULE: "Rules"}
#: What the report counts each day, in the order of its columns and of the file that keeps them. Second opinion's
#: four stand together, last: its page, the codes and the reviews, read left to right, then the reviews by rule.
FUNNEL = ("Opinion", *STEPS.values())
COLUMNS = (*(name for name in PAGES if name not in FUNNEL), "Readers", "Python", "Previews", *FUNNEL)
#: Python is started by the app's worker, which reads runtime.json past every cache as it starts. The app's own
#: Python used to be fetched as bootstrap.py; a build now ships it in an archive kept for a year, which a returning
#: browser does not ask for again. The page reads runtime.json too, for the copy it keeps for use without a network,
#: and so does the multivariate page's worker: the Referer, which names the worker, tells those apart.
PYTHON = "/runtime.json"
WORKER = "/worker.js"
CARD = "/og-card.png"
#: The small file the app's worker asks for as its start reaches a step, past every cache, and the two steps its
#: query names: once Pyodide and its packages are loaded and process-improve is next, and as the worker says Python
#: is ready (``mark`` in web/worker.js). Pyodide and its packages come from jsDelivr, which this log never sees, and
#: a browser keeps the app's wheel for a year: without these two lines the log holds no end of any start, and of
#: one that downloads nothing no step after the worker's first. A build before 11 December 2026 asked for no such
#: file, and its starts are not timed.
START = "/start.txt"
INSTALLING, READY = "installing", "ready"
#: The three requests of the app's worker that a start is timed by, in the order a start makes them: its reading of
#: PYTHON as it starts, then START at its two steps. With the opening of the app before them, they are the four
#: moments a start's three parts lie between.
STARTED = "started"
MOMENTS = (STARTED, INSTALLING, READY)
#: The process-improve wheel, in the build's folder named by digest. A browser downloads it once a build, and keeps
#: it: a start that asks for it is a browser's first of that build.
WHEEL = re.compile(r"/wheels/\w+/process_improve-[^/]+\.whl")
DOWNLOADED = "downloaded"
#: The three kinds of start the report times apart, by what the browser had to download: Pyodide and the wheel on a
#: first visit, the wheel alone on the first visit after a deploy, and nothing on any other. A first visit is told
#: from one after a deploy by whether the reader had opened the app before, in the log read. A reader is a network
#: and a browser, so the two are approximate: a reader back from another network, or in a private window, is filed
#: under the other.
KINDS = ("First visit", "After a deploy", "Returning")
#: A start that took longer is a page left open while it waited for a network: not a time to start.
LONGEST_START = 600
#: The query parameter a link says where it was posted by, and the tag it can hold. The app drops the parameter
#: from its address once open (REF_PARAM in web/campaign.js), so a reload is not one more visit from that place.
#: The log holds whatever a request sent and the report prints to a terminal, so a tag is a short plain word;
#: anything else is not counted.
REF = "ref"
TAG = re.compile(r"[a-z0-9][a-z0-9_-]{0,23}")
#: What a reader's browser asks for after a page: its stylesheet and its scripts. A robot that sends a made-up
#: Referer to be listed where readers came from (referrer spam) asks for the page alone, so only a reader that
#: asked for one of these names a place.
#: shortcut: a robot that runs a whole browser is listed; name its site in a list here when one shows up.
BROWSER_FILES = (".css", ".js")
#: A bar for each row of the report, from none to the most a page had in a row.
BARS = " ▁▂▃▄▅▆▇█"
#: User agents that are not a reader at a browser: robots, link-preview fetchers, monitors, and
#: the deploy's own checks, which run headless Chromium and Python's urllib.
NOT_A_READER = re.compile(
    r"bot|crawl|spider|slurp|preview|externalhit|whatsapp|telegram|discord|slack|skype|embedly|iframely|"
    r"mastodon|headless|lighthouse|python|curl|wget|httpx|go-http|okhttp|java/|libwww|scrapy|uptime|^$",
    re.IGNORECASE,
)
#: The fetchers a chat or a social site sends to show a link's card.
PREVIEWER = re.compile(
    r"slack|externalhit|facebook|twitter|whatsapp|telegram|discord|linkedin|skype|embedly|iframely|"
    r"mastodon|applebot|teams|redditbot|pinterest",
    re.IGNORECASE,
)


@dataclass
class Day:
    """What one day's requests add up to."""

    pages: Counter[str] = field(default_factory=Counter)
    readers: set[tuple[str, str]] = field(default_factory=set)
    python: int = 0
    previews: int = 0
    steps: Counter[str] = field(default_factory=Counter)
    #: Each start the log timed, by its kind (:data:`KINDS`), as its three parts in seconds: opening the page to the
    #: worker's start, Pyodide and its packages, and process-improve with the page's own Python. They add up to the
    #: time from opening the app to Python ready. Not in the kept file.
    starts: dict[str, list[tuple[float, ...]]] = field(default_factory=lambda: defaultdict(list))

    def counts(self) -> dict[str, int]:
        """Return the day's counts, as the report's columns and the file that keeps them name them."""
        others = {"Readers": len(self.readers), "Python": self.python, "Previews": self.previews}
        counted = {**self.pages, **self.steps, **others}
        return {name: counted.get(name, 0) for name in COLUMNS}


@dataclass
class Start:
    """A reader's opening of the app, and what its worker has asked for since."""

    opened: float
    back: bool  # the reader had opened the app before
    marks: dict[str, float] = field(default_factory=dict)  # when each request began, by what it marks

    def timed(self) -> tuple[str, tuple[float, ...]] | None:
        """Return the start's kind and its three parts in seconds, or None for a start the log does not hold whole:
        a moment missing, the moments out of order, or a page left open longer than :data:`LONGEST_START`.
        """
        if not set(MOMENTS) <= self.marks.keys():
            return None
        moments = [self.opened, *(self.marks[name] for name in MOMENTS)]
        if moments != sorted(moments) or moments[-1] - moments[0] > LONGEST_START:
            return None
        downloaded = "After a deploy" if self.back else "First visit"
        kind = downloaded if DOWNLOADED in self.marks else "Returning"
        return kind, tuple(later - earlier for earlier, later in itertools.pairwise(moments))


@dataclass
class Stopwatch:
    """Time each start the log holds whole: a reader's opening of the app, then each of :data:`MOMENTS` once.

    A line's ``ts`` is when the response ended, and ``duration`` how long it took: a moment is when the request
    began. A reader is a network and a browser, so two starts that overlap (two tabs, a class behind one address)
    look like one reader's: a request seen twice since the opening says so, and neither start is timed.
    """

    underway: dict[tuple[str, str], Start] = field(default_factory=dict)  # each reader's last opening of the app
    known: set[tuple[str, str]] = field(default_factory=set)  # the readers who have opened the app

    def see(self, asked: SplitResult, reader: tuple[str, str], entry: dict, day: Day | None) -> None:
        """Note a reader's request, and add the start it ends to ``day``: None for a day before the period, whose
        requests are read to know the reader by.

        The Referer tells the app's worker from the page and from the workers of the other pages, which read some
        of the same files.
        """
        request = entry["request"]
        began = entry.get("ts", 0) - entry.get("duration", 0)
        if page(asked.path) == "Home" and navigated(request):
            self.underway[reader] = Start(began, back=reader in self.known)
            self.known.add(reader)
            return
        start, mark = self.underway.get(reader), moment(asked)
        if not start or not mark or split(header(request, "Referer")).path != WORKER:
            return
        if mark in start.marks:  # a second worker has asked for the same: not one start, and neither is timed
            del self.underway[reader]
            return
        start.marks[mark] = began
        if mark == READY and day and (timed := start.timed()):
            kind, parts = timed
            day.starts[kind].append(parts)


def moment(asked: SplitResult) -> str | None:
    """Name what a request of the app's worker marks in a start, or None for a request that marks nothing."""
    if asked.path == PYTHON:
        return STARTED
    if WHEEL.fullmatch(asked.path):
        return DOWNLOADED
    return asked.query if asked.path == START and asked.query in {INSTALLING, READY} else None


def split(address: str) -> SplitResult:
    """Split an address into its parts. The log holds whatever a request sent: an address that cannot be split, as
    one with a bracket that closes no host, has no parts, and stops no report.
    """
    try:
        return urlsplit(address)
    except ValueError:
        return urlsplit("")


def page(path: str) -> str | None:
    """Name the page a path is, or None for a file that is no page: a script, an image, the data a page reads."""
    for name, paths in PAGES.items():
        if path in paths:
            return name
    if not path.endswith(("/", ".html")):
        return None
    return "Catalog" if path.startswith("/catalog/") else "Other"


def step(entry: dict) -> str | None:
    """Name the column a step of Second opinion is counted in, or None: a step that was answered a reader."""
    request = entry["request"]
    path = split(request.get("uri", "")).path
    asked = "GET" if path == BY_RULE else "POST"
    answered = request.get("method") == asked and entry.get("status") == 200
    reader = not NOT_A_READER.search(header(request, "User-Agent"))
    return STEPS.get(path) if answered and reader else None


def lines(paths: Iterable[Path]) -> Iterator[str]:
    """Yield every line of the log files, the rolled ones gzipped."""
    for path in sorted(paths):
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8", errors="replace") as log:
            yield from log


def requests(log: Iterable[str]) -> Iterator[dict]:
    """Yield each logged request, skipping a line a rotation cut short."""
    for line in log:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and isinstance(entry.get("request"), dict):
            yield entry


def header(request: dict, name: str) -> str:
    """Return the first value of a request header, or an empty string."""
    return (request.get("headers", {}).get(name) or [""])[0]


def navigated(request: dict) -> bool:
    """Whether a browser asked for a page to show it. The app asks for its own pages again with ``fetch``, for the
    copy it keeps for use without a network (web/offline.js): no reader opened those. A browser that does not say
    how it asked, as Safari before 16.4, is taken to show the page.
    """
    return header(request, "Sec-Fetch-Mode") in {"", "navigate"}


def came_from(query: str, referer: str) -> str | None:
    """Name where a page view came from: the tag its link carried, else the site that linked here, else None."""
    tag = parse_qs(query).get(REF, [""])[0].lower()
    if TAG.fullmatch(tag):
        return f"?{REF}={tag}"
    host = split(referer).hostname
    return host if host and host != SITE and not host.endswith(f".{SITE}") else None


def tally(entries: Iterable[dict], since: datetime) -> tuple[dict[str, Day], Counter[str]]:
    """Add up the requests made since ``since``: what each day saw, and where readers came from.

    A reader is a network and a browser. Where one came from is counted once its browser has asked for a page's
    stylesheet or scripts, at any time since ``since``: the page comes first in the log, so it is counted last.
    A request before ``since`` is read for the stopwatch alone, which knows a reader by an earlier opening.
    """
    days: dict[str, Day] = defaultdict(Day)
    came: list[tuple[tuple[str, str], str | None]] = []  # each page view: its reader, and the place it names
    browsers: set[tuple[str, str]] = set()
    stopwatch = Stopwatch()
    for entry in entries:
        when = datetime.fromtimestamp(entry.get("ts", 0), UTC)
        request = entry["request"]
        if when >= since and (took := step(entry)):
            days[when.strftime("%Y-%m-%d")].steps[took] += 1
        if request.get("method") != "GET" or entry.get("status") not in {200, 304}:
            continue
        day = days[when.strftime("%Y-%m-%d")] if when >= since else None
        asked, agent = split(request.get("uri", "")), header(request, "User-Agent")
        path, reader = asked.path, (request.get("client_ip") or request.get("remote_ip", ""), agent)
        if day and path == CARD and PREVIEWER.search(agent):
            day.previews += 1
            continue
        if NOT_A_READER.search(agent):
            continue
        stopwatch.see(asked, reader, entry, day)
        if not day:
            continue
        if (name := page(path)) and navigated(request):
            day.pages[name] += 1
            day.readers.add(reader)
            came.append((reader, came_from(asked.query, header(request, "Referer"))))
        elif path == PYTHON and split(header(request, "Referer")).path == WORKER:
            day.python += 1
        elif path.endswith(BROWSER_FILES):
            browsers.add(reader)
    return days, Counter(source for reader, source in came if source and reader in browsers)


def kept(path: Path) -> dict[str, dict[str, int]]:
    """Return the counts the file keeps, by day; none where there is no file. A column it lacks counts nothing."""
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        return {row["Day"]: {name: int(row.get(name) or 0) for name in COLUMNS} for row in csv.DictReader(file)}


def keep(path: Path, days: dict[str, Day], today: date) -> list[str]:
    """Add to the file the counts of each day before ``today`` that it lacks, and return those days.

    The file is written whole, in the order of the days and with the columns of now, so a column added later is
    filled with zeros for the days before it. A day the file keeps is never written again: once the log has
    forgotten part of a day, the file's count is the whole one. The oldest day the log holds when the file is
    first written may be partial.
    """
    rows = kept(path)
    added = sorted(name for name in days if name < today.isoformat() and name not in rows)
    if added:
        rows |= {name: days[name].counts() for name in added}
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.part")
        with part.open("w", newline="", encoding="utf-8") as file:
            out = csv.DictWriter(file, fieldnames=["Day", *COLUMNS])
            out.writeheader()
            out.writerows({"Day": name, **rows[name]} for name in sorted(rows))
        part.replace(path)
    return added


def written_since(paths: Iterable[Path], since: datetime) -> list[Path]:
    """Return the log files written to since ``since``: a rolled file last written before then holds nothing after."""
    return [path for path in paths if datetime.fromtimestamp(path.stat().st_mtime, UTC) >= since]


def readers(days: dict[str, Day], kept_days: dict[str, dict[str, int]], first: date, last: date) -> list[list]:
    """Return ``[day, readers]`` for each day from ``first`` to ``last``: from the log where it holds the day, else as
    kept. The days before the first that either knows are left out, as the site had no count then; a day after it
    that neither holds had no reader.
    """
    out = []
    for offset in range((last - first).days + 1):
        name = (first + timedelta(days=offset)).isoformat()
        if name in days:
            out.append([name, len(days[name].readers)])
        elif name in kept_days:
            out.append([name, kept_days[name]["Readers"]])
        elif out:
            out.append([name, 0])
    return out


def publish(path: Path, paths: list[Path], kept_path: Path, now: datetime) -> dict:
    """Write to ``path``, as JSON, the readers of each of the last :data:`PUBLIC_DAYS` finished days and of the last
    24 hours, and return what was written.

    The last 24 hours, not today so far, is what the footer says and puts its dot on: a count from midnight would
    start each day near nothing. The finished days the file of kept counts holds are read from it; the log is read
    from the day after its last one, or from yesterday, which the daily job may not have kept yet, and which the
    last 24 hours reach back into. So an hourly run reads a day or two of the log, not a year of it. The file holds
    numbers alone, and when they were written: nothing of a reader's.
    """
    last = now.date() - timedelta(days=1)  # the last finished day
    first = last - timedelta(days=PUBLIC_DAYS - 1)
    kept_days = kept(kept_path)
    after = max((date.fromisoformat(name) for name in kept_days), default=first - timedelta(days=1))
    since = datetime.combine(max(first, min(after + timedelta(days=1), last)), time.min, tzinfo=UTC)
    entries = list(requests(lines(written_since(paths, since))))
    days, _ = tally(entries, since)
    recent, _ = tally(entries, now - timedelta(hours=24))  # its two calendar days, whose readers may overlap
    written = {
        "updated": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "days": readers(days, kept_days, first, last),
        "last_24_hours": len(set().union(*(day.readers for day in recent.values()))),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.part")
    part.write_text(json.dumps(written, separators=(",", ":")) + "\n", encoding="utf-8")
    part.chmod(0o644)  # Caddy reads it, as another user
    part.replace(path)
    return written


def start(when: date, by: str) -> date:
    """Return the first day of the row a day falls in: the day itself, the Monday of its week, or its month's first."""
    if by == "week":
        return when - timedelta(days=when.weekday())
    return when.replace(day=1) if by == "month" else when


def period(when: date, by: str) -> str:
    """Name the row a day falls in: the day itself, the Monday of its week, or its month."""
    return start(when, by).strftime("%Y-%m") if by == "month" else start(when, by).isoformat()


def bars(values: list[float]) -> str:
    """Draw values as a line of bars, the largest the tallest; a row with none is a blank."""
    top = max(values, default=0) or 1
    return "".join(BARS[0] if not v else BARS[max(1, round(v / top * (len(BARS) - 1)))] for v in values)


def pooled(days: dict[str, Day], first: date, last: date) -> dict[str, list[tuple[float, ...]]]:
    """Pool the starts of the days from ``first`` to ``last``, by kind of start."""
    out: dict[str, list[tuple[float, ...]]] = defaultdict(list)
    for name, seen in days.items():
        if first.isoformat() <= name <= last.isoformat():
            for kind, starts in seen.starts.items():
                out[kind] += starts
    return out


def start_times(days: dict[str, Day], first: date, last: date) -> list[str]:
    """Say how long Python took to start from ``first`` to ``last``: the median, and the time 9 in 10 starts took no
    longer than, for each kind of start apart; then the median of each of its parts. Nothing where the log timed no
    start.
    """
    starts = pooled(days, first, last)
    if not starts:
        return []
    out = ["", "From opening the app to Python ready:"]
    for kind in KINDS:
        if seconds := sorted(sum(parts) for parts in starts[kind]):
            nine_in_ten = seconds[math.ceil(0.9 * len(seconds)) - 1]
            middle = statistics.median(seconds)
            out.append(f"  {kind:<15} median {middle:.1f} s, 9 in 10 within {nine_in_ten:.1f} s, of {len(seconds)}")
    out += ["", "Where the time went, the median of each part (medians, so they need not add up to the one above):"]
    for kind in KINDS:
        if each := starts[kind]:
            page_s, pyodide_s, ours_s = (statistics.median(part) for part in zip(*each, strict=True))
            out.append(f"  {kind:<15} page {page_s:.1f} s, Pyodide {pyodide_s:.1f} s, process-improve {ours_s:.1f} s")
    return out


def report(
    days: dict[str, Day],
    keeps: dict[str, dict[str, int]],
    referrers: Counter[str],
    first: date,
    last: date,
    by: str = "day",
) -> str:
    """Lay out a row per day, week or month from ``first`` to ``last``, the period's totals, and each page's trend.

    A day the file keeps is read from it, and any other from the log. Readers are counted a day: a week's or a
    month's row, and the period's, give the average a day. A period of weeks or months starts with a whole one,
    and the row of the week or month still going is marked as so far.
    """
    first = start(first, by)
    rows: dict[str, list[dict[str, int]]] = defaultdict(list)
    for n in range((last - first).days + 1):
        when = first + timedelta(days=n)
        rows[period(when, by)].append(keeps.get(when.isoformat()) or days.get(when.isoformat(), Day()).counts())

    def summed(counts: list[dict[str, int]]) -> list[str]:
        each = [str(sum(c[name] for c in counts)) for name in COLUMNS]
        readers = sum(c["Readers"] for c in counts) / len(counts)
        each[COLUMNS.index("Readers")] = f"{readers:.0f}" if by == "day" and len(counts) == 1 else f"{readers:.1f}"
        return each

    head = {"day": "Day", "week": "Week of", "month": "Month"}[by]
    going = by != "day" and start(last + timedelta(days=1), by) == start(last, by)  # the last row is not over
    named = [f"{name}*" if going and name == period(last, by) else name for name in rows]
    table = [(head, *COLUMNS), *((name, *summed(counts)) for name, counts in zip(named, rows.values(), strict=True))]
    table.append(("All", *summed([c for counts in rows.values() for c in counts])))
    width = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    lines = [
        "  ".join([row[0].ljust(width[0]), *(c.rjust(w) for c, w in zip(row[1:], width[1:], strict=True))])
        for row in table
    ]
    out = [f"{SITE}, {first} to {last} (UTC), a row a {by}", "", *lines, ""]
    out.append(
        "Readers are distinct networks and browsers in a day: approximate. Over several days, the average a day."
    )
    if going:
        out.append(f"* The {by} so far, to {last}.")
    if len(rows) > 1:
        out += ["", f"Each page over the period, a bar a {by}:"]
        for name in [*(name for name in COLUMNS if name in PAGES), "Readers"]:
            values = [
                sum(c[name] for c in counts) / len(counts) if name == "Readers" else sum(c[name] for c in counts)
                for counts in rows.values()
            ]
            out.append(f"  {name:<13} {bars(values)}".rstrip())  # a page no one opened shows its name alone
    out += start_times(days, first, last)
    if referrers:
        out += ["", "Where readers came from", *(f"  {host:<30} {n:>6}" for host, n in referrers.most_common(10))]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """Print the report for the last ``--days`` days, today included.

    ``--keep`` keeps the finished days instead, and ``--public`` writes the public file: neither prints anything.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=28, help="how many days to report, today included (%(default)s)")
    parser.add_argument("--by", choices=("day", "week", "month"), default="day", help="a row a day, week or month")
    parser.add_argument(
        "--keep", action="store_true", help="add the finished days the file lacks to it, and print nothing"
    )
    parser.add_argument(
        "--public", metavar="FILE", help=f"write the readers of the last {PUBLIC_DAYS} days and 24 hours there, as JSON"
    )
    parser.add_argument("--log", default=LOGS, help="the access log's files, a pattern in the last part (%(default)s)")
    parser.add_argument("--kept", default=KEPT, help="the file that keeps each finished day's counts (%(default)s)")
    args = parser.parse_args(argv)
    pattern = Path(args.log)
    paths = list(pattern.parent.glob(pattern.name))
    if not paths:
        print(f"no log files match {args.log}", file=sys.stderr)
        return 1
    if args.public:
        publish(Path(args.public), paths, Path(args.kept), datetime.now(UTC))
        return 0
    last = datetime.now(UTC).date()
    if args.keep:
        days, _ = tally(requests(lines(paths)), datetime.fromtimestamp(0, UTC))
        keep(Path(args.kept), days, last)
        return 0
    first = last - timedelta(days=args.days - 1)
    days, referrers = tally(requests(lines(paths)), datetime.combine(first, time.min, tzinfo=UTC))
    print(report(days, kept(Path(args.kept)), referrers, first, last, args.by))
    return 0


if __name__ == "__main__":
    sys.exit(main())
