"""How Factorial works (``web/technical-details-how-factorial-works.html``): what it says must stay true of the code.

The page says what reaches the server, where to read the code and how to build and serve the app.
Each of those is checked here against the file it describes, so a change to the server's
configuration, the build script or the repository's layout cannot leave the page describing an
app that no longer exists. The versions it lists are read at run time from the files the app
loads (``runtime.json`` and ``wheels/manifest.json``), so none is written into the page.

The page is written for a reader of the app: each part answers a question in plain words, and
what only some readers ask is under the answer, in a fold. That is checked here too.
"""

from __future__ import annotations

import ast
import json
import re

from tests.web._support import ROOT, WEB, source

REPOSITORY = "https://github.com/kgdunn/process-improve/"


def about() -> str:
    return " ".join(source("technical-details-how-factorial-works.html").split())


def source_of(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


#: Words for a reader who checks how it is done. Each is said in a fold, and none in an answer. The license's name
#: is not one of them: it is the answer to what the person who approves software asks of the cost.
FOR_THE_FOLDS = (
    "IndexedDB",
    "local storage",
    "service worker",
    "Web Worker",
    "WebAssembly",
    "CPython",
    "Pyodide",
    "Plotly.js",
    "JSON",
    "SHA-256",
    "User-Agent",
    "IPv4",
    "wheel",
    ".xlsx",
    ".ipynb",
)


def test_each_part_answers_a_question_in_plain_words_and_folds_the_rest():
    text = about()
    parts = re.findall(r'<section aria-labelledby="(h-[\w-]+)">(.*?)</section>', text)
    assert len(parts) >= 8
    for name, part in parts:
        heading = re.search(rf'<h2 id="{name}">([^<]+)</h2>', part)
        assert heading, name
        assert heading[1].endswith("?"), f"{name}: the question a reader asks"
        answer, fold, folded = part.partition('<details class="fold">')
        assert "<p>" in answer, f"{name}: its answer comes first"
        assert fold, f"{name}: the rest is in a fold"
        assert folded.count("<summary>") == 1, f"{name}: one fold, which says what it holds"
        assert folded.strip().endswith("</details>"), f"{name}: nothing follows the fold"
    assert text.count('<details class="fold">') == len(parts)


def test_what_is_in_bold_is_a_sentence_with_its_period():
    """A point opens with a sentence in bold: none trails a comma. The names in the drawing's boxes are no points.

    One point is a question, with its mark: why Factorial is free to use.
    """
    text = re.sub(r'<div class="flow__box[^"]*"><strong>[^<]+</strong>', "", about())
    bold = [re.sub(r"<[^>]+>", "", words) for words in re.findall(r"<strong>(.+?)</strong>", text)]
    assert len(bold) > 25
    assert [words for words in bold if not words.endswith(".")] == ["Why is it free to use?"]
    assert not re.search(r"</strong>[,:;]", text), "and nothing but a new sentence follows it"


def organization() -> tuple[str, str]:
    """Return the organization's part of the page as its answers, and what its fold holds."""
    part = re.search(r'<section aria-labelledby="h-organization">(.*?)</section>', about())[1]
    answers, _, folded = part.partition('<details class="fold">')
    return answers, folded


def test_the_organization_s_answers_each_lead_to_the_part_that_says_more():
    """A link under an answer is named by the question of the part it leads to, so a reader knows where it goes."""
    text = about()
    answers, folded = organization()
    assert '<a href="#h-organization">the answers for your organization</a>' in text, "from what the page is in short"
    rows = re.findall(r"<div><dt>([^<]+)</dt> <dd>(.+?)</dd></div>", answers)
    assert len(rows) == 9
    assert all(question.endswith("?") for question, _ in rows)
    links = re.findall(r'<a href="#(h-[\w-]+)">([^<]+)</a>', answers + folded)
    assert len(links) >= 7
    for name, words in links:
        assert f'<h2 id="{name}">{words}</h2>' in text, name
    accuracy = " ".join(source("validation.html").split())
    assert '<a href="validation.html">Is Factorial accurate?</a>' in answers
    assert "<h1>Is Factorial accurate?</h1>" in accuracy


def test_the_organization_s_answers_are_what_the_server_and_the_record_say():
    """The hosts and the headers are the server's, the license is the repository's, and the counts are the record's."""
    answers, folded = organization()
    caddy = source_of("deploy/factorial/factorial.caddy")
    policy = re.search(r'Content-Security-Policy "([^"]+)"', caddy)[1]
    hosts = set(re.findall(r"https://([\w.-]+)", policy))
    assert hosts == {"cdn.jsdelivr.net", "pypi.org", "files.pythonhosted.org"}, "jsDelivr, and PyPI's two names"
    assert "Three: factori.al, jsDelivr and PyPI." in answers
    assert "<strong>A firewall has four names to allow.</strong>" in folded
    for host in ("factori.al", *sorted(hosts)):
        assert f"<code>{host}</code>" in folded, host
    block = re.search(r"header \{\s*(Content-Security-Policy .+?)\n\t\}", caddy, flags=re.DOTALL)[1]
    sent = [line.split()[0] for line in block.splitlines() if not line.strip().startswith("-")]
    assert "<strong>The server sends six security headers with every page.</strong>" in folded
    assert len(sent) == 6
    for header in sent:
        assert f"<code>{header}</code>" in folded, header

    assert "The code is open source, under the MIT license." in answers
    assert source_of("LICENSE").startswith("MIT License"), "the license the answer names"
    assert f'<a href="{REPOSITORY}blob/main/LICENSE"' in folded

    # What the answer on the server says is said, in the same words, in the part it leads to.
    servers = " ".join(re.search(r'<section aria-labelledby="h-servers">(.*?)</section>', about())[1].split())
    for kept in ("no accounts, no cookies and no tracking script", "kept for 366 days", '"Keep me up to date"'):
        assert kept in answers, kept
        assert kept in servers, kept

    packages = json.loads(source("checked.json"))["packages"]
    number = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][len(packages)]
    assert f"against {number} open-source packages in R and Python" in answers
    tests = re.search(r"checked by (about [\d,]+) automated tests of the app", " ".join(source("FEATURES.md").split()))[
        1
    ]
    assert f"{tests.capitalize()} automated tests of the app pass before a version is published." in answers


def test_the_answers_have_none_of_the_words_kept_for_the_folds():
    """What a reader sees before opening a fold is in plain words: the words of files and servers are inside."""
    text = about()
    shown = text[text.index("<main") : text.index("</main>")]  # what the page says: its scripts are outside it
    shown = re.sub(r"<svg\b.*?</svg>", "", shown)  # a drawing's markup is no words: its words are in its caption
    answers = re.sub(r'<details class="fold">.*?</details>', "", shown)
    assert len(answers) < len(shown) / 2, "most of the page's words are in its folds"
    for word in FOR_THE_FOLDS:
        assert word.lower() not in answers.lower(), word
        assert word.lower() in shown.lower(), f"{word}: said in a fold, for a reader who asks"


PAGE = "technical-details-how-factorial-works.html"


def test_the_app_s_footer_links_to_it():
    link = f'<li><a href="{PAGE}">How it works</a></li>'
    assert link in " ".join(source("index.html").split())


def test_its_old_address_forwards_to_it_with_the_link_s_query_and_place():
    """Links shared before the page was renamed, on 20 November 2026, still reach it, and search engines move on."""
    old = " ".join(source("about.html").split())
    assert f'<link rel="canonical" href="https://factori.al/{PAGE}">' in old
    assert '<meta name="robots" content="noindex">' in old
    assert f'<meta http-equiv="refresh" content="0; url={PAGE}">' in old
    assert f'location.replace("{PAGE}" + location.search + location.hash)' in old
    caddy = source_of("deploy/factorial/factorial.caddy")
    assert f"redir /about.html /{PAGE}{{?query}} permanent" in caddy, "a 301 on the server, keeping ?ref="


def test_a_shared_link_to_it_names_it_with_its_own_address():
    assert f'<link rel="canonical" href="https://factori.al/{PAGE}">' in about()
    assert f'<meta property="og:url" content="https://factori.al/{PAGE}">' in about()


def test_every_link_into_the_repository_names_a_path_that_exists():
    paths = re.findall(
        rf'href="{re.escape(REPOSITORY)}(?:tree|blob)/main/([^"]+)"',
        source("technical-details-how-factorial-works.html"),
    )
    assert len(paths) >= 5, "the links to the code a reader would audit"
    for path in paths:
        assert (ROOT / path).exists(), path


def test_each_function_it_says_python_answers_with_is_one_bootstrap_calls():
    """The worker's functions, a study of one factor's tests among them, are each one ``web/bootstrap.py`` uses.

    It imports most by name. Those that fit a model it takes from the experiments package as it calls them
    (``doe.analyze_experiment``): imported by name they would load statsmodels as the page starts.
    """
    bullet = re.search(r"<li><strong>A Web Worker runs Python\.</strong>(.+?)</li>", about())[1]
    named = set(re.findall(r"<code>(\w+)</code>", bullet))
    assert {"analyze_experiment", "bartlett_test", "kruskal_wallis_test"} <= named
    nodes = list(ast.walk(ast.parse(source("bootstrap.py"))))
    imported = {alias.name for node in nodes if isinstance(node, ast.ImportFrom) for alias in node.names}
    attributes = [node for node in nodes if isinstance(node, ast.Attribute)]
    of_the_package = {node.attr for node in attributes if ast.unparse(node.value) == "doe"}
    assert {"analyze_experiment", "analyze_functional_experiment"} <= of_the_package
    assert named <= imported | of_the_package, named - imported - of_the_package


def test_what_it_says_the_server_keeps_is_what_the_server_is_configured_to_keep():
    caddy = (ROOT / "deploy" / "factorial" / "factorial.caddy").read_text(encoding="utf-8")
    ipv4, ipv6 = re.search(r"ip_mask \{\s*ipv4 (\d+)\s*ipv6 (\d+)", caddy).groups()
    hours = int(re.search(r"roll_keep_for (\d+)h", caddy).group(1))
    text = about()
    assert f"the first {ipv4} bits of an IPv4 address, the first {ipv6} of an IPv6 one" in text
    assert f"kept for {hours // 24} days" in text


def test_what_it_says_of_feedback_is_what_the_dialog_and_the_relay_do():
    """Sent only on Send, the screenshot unless unticked, the study only if ticked, and the relay's code a link away."""
    text = about()
    bullet = re.search(r"<li><strong>Feedback reaches factori\.al only when you press Send\.</strong>(.+?)</li>", text)[
        1
    ]
    form = " ".join(source("feedback.js").split())
    assert '<input type="checkbox" id="feedback-screenshot" name="screenshot" checked>' in form
    assert "a screenshot of the tab unless you untick it" in bullet
    assert '<input type="checkbox" id="feedback-study" name="study">' in form
    assert "your study only if you tick it" in bullet
    assert "the email provider that sends the site's mail" in bullet
    assert f'<a href="{REPOSITORY}blob/main/deploy/factorial/feedback_relay.py"' in bullet
    assert "Read the code" in bullet
    relay = source_of("deploy/factorial/feedback_relay.py")
    assert 'def log_message(self, *_: object) -> None:\n        """Say nothing' in relay, "no request line in the log"
    footer = " ".join(source("index.html").split())
    assert "nothing on our server" in footer
    assert '<button type="button" class="link" data-feedback="general">Send feedback</button>' in footer, (
        "the footer names the one report sent to the server"
    )


def test_what_it_says_of_a_second_opinion_is_what_the_page_and_the_relay_do():
    """Sent only on the button, as text; what the relay takes, counts and writes down; and its code a link away."""
    text = about()
    bullet = re.search(
        r'<li><strong>A report reaches Second opinion only when you press "(.+?)"\.</strong>(.+?)</li>', text
    )
    button, said = bullet[1], bullet[2]
    form = " ".join(source("second-opinion/index.html").split())
    assert f'<button type="submit" class="primary" id="review-it">{button}</button>' in form
    assert "the file itself goes nowhere" in form
    assert "We keep no copy." in form
    assert '<input type="checkbox" id="updates" name="updates" aria-describedby="updates-hint">' in form
    relay = source_of("deploy/factorial/review_relay.py")
    most = int(re.search(r"^CHARACTERS = ([0-9_]+)$", relay, re.MULTILINE)[1])
    assert f"at most {most:,} characters" in said
    assert re.search(r"^PER_MAILBOX = 1$", relay, re.MULTILINE)
    assert "one review a day for an address" in said
    assert "hashlib.blake2b(mailbox(to).encode(), key=self.key" in relay
    assert "a keyed hash of the address in that day's count" in said
    assert "def log_message(self, *_: object) -> None:" in relay, "no request line in the relay's own log"
    counted_from = int(re.search(r"^COUNTED_FROM = ([0-9]+)$", relay, re.MULTILINE)[1])
    assert f"from {counted_from} reviews on and a day late" in said, "when the page shows the log's counts"
    assert 'if each["day"] < before' in relay, "a review is counted from the day after it ended"
    assert '<section class="review__part" id="counts" aria-labelledby="counts-title" hidden>' in form
    box = re.search(
        r'<label for="updates"><input type="checkbox" id="updates" name="updates"[^>]*> (.+?)</label>', form
    )
    assert f'The form\'s box, "{box[1]}", is not ticked until you tick it.' in said
    assert f'factori.al keeps no copy of it. It keeps your email address only if you tick "{box[1]}".' in text
    assert "if updates:  # the code proved the address" in relay, "the address, when the box is ticked"
    assert '"email": to' in relay, "and nothing else"
    assert "The relay writes none of them down." in said
    assert f'<a href="{REPOSITORY}blob/main/deploy/factorial/review_relay.py"' in said
    assert "Read the code" in said


def test_what_it_says_of_lockers_is_what_the_locker_and_the_page_do():
    """The sizes, the days, the counts and the code it names are those of web/locker.js and the locker."""
    text = about()
    server = source_of("deploy/factorial/encrypted_study_locker.py")
    module = source("locker.js")
    padded = re.search(r"export const PADDED = \[(\d+), (\d+), (\d+)\];", module).groups()
    assert re.search(r"^PADDED = \(" + ", ".join(padded) + r"\)$", server, flags=re.MULTILINE), "the page's sizes"
    kib = [str(int(size) // 1024) for size in padded]
    assert f"padded to {kib[0]}, {kib[1]} or {kib[2]} KiB" in text

    expiry, lockers, budget = (
        re.search(rf"^{name} = (\d+)", server, flags=re.MULTILINE)[1]
        for name in ("EXPIRY_DAYS", "NEW_LOCKERS", "BUDGET")
    )
    assert re.search(r"^BUDGET = \d+ \* 2\*\*20$", server, flags=re.MULTILINE), "the budget in MiB"
    assert f"nobody changes for {expiry} days" in text
    assert f"at most {lockers} new lockers a day" in text
    assert f"when it holds {budget} MiB" in text
    assert 'const LABELS = { key: "factorial locker: key", write: "factorial locker: write" };' in module
    assert 'WRITE_LABEL = b"factorial locker: write"' in server, "the page and the locker derive the same token"
    assert f'<a href="{REPOSITORY}blob/main/deploy/factorial/encrypted_study_locker.py"' in text
    assert 'def log_message(self, *_: object) -> None:\n        """Say nothing' in server, "no request line in the log"
    caddy = source_of("deploy/factorial/factorial.caddy")
    assert "request>headers>Authorization delete" in caddy, "the header a locker's name and token travel in"


def test_the_picture_of_a_locker_says_one_thing_and_points_to_the_code_that_does_it():
    """Both drawings, wide and tall, carry the same words for a reader who cannot see them; the key never reaches the
    server in either; and the code it invites the reader to audit is the code that makes and uses the key.
    """
    text = about()
    part = re.search(r'<section aria-labelledby="h-locker">(.*?)<details class="fold">', text)[1]
    labels = re.findall(
        r'<svg class="locker-picture__(?:wide|tall)" viewBox="[^"]+" role="img" aria-label="([^"]+)">', part
    )
    assert len(labels) == 2
    assert labels[0] == labels[1], "the two drawings say the same"
    assert "has no key, so it cannot open it" in labels[0]
    assert "The key travels in the link, which you send yourself" in labels[0]
    assert part.count('class="key-words">has no key: cannot open it</text>') == 2
    assert "<figcaption>The study goes through factori.al locked." in part
    audit = re.search(r'<p class="locker-audit">(.+?)</p>', part)[1]
    for path in ("web/locker.js", "deploy/factorial/encrypted_study_locker.py", "tests/web/e2e/test_lockers.py"):
        assert f'href="{REPOSITORY}blob/main/{path}"' in audit, path
    module = source("locker.js")
    for name in ("lockerOf", "seal"):  # the functions the paragraph names, which make the key and encrypt with it
        assert f"<code>{name}</code>" in audit
        assert re.search(rf"^export (?:async )?function {name}\(", module, flags=re.MULTILINE), name
    imported = re.search(r'import \{ ([^}]+) \} from "\./locker\.js";', text)[1].split(", ")
    for name in imported:  # the proof runs the app's own code, and only what locker.js exports
        assert re.search(rf"^export (?:async )?(?:function|const) {name}\b", module, flags=re.MULTILINE), name
    server = source_of("deploy/factorial/encrypted_study_locker.py")
    assert "factorial locker: key" not in server, "the locker derives no key: only the write token's label is there"


def test_the_build_it_prints_is_the_build_script_s():
    text = source("technical-details-how-factorial-works.html")
    command = re.search(r"uv run python (scripts/build_web_app\.py) (.+)\n", text)
    assert command
    assert (ROOT / command.group(1)).is_file()
    script = source_of(command.group(1))
    for option in re.findall(r"(--[\w-]+)", command.group(2)):
        assert f'"{option}"' in script, option
    port = re.search(r'"--port", type=int, default=(\d+)', script).group(1)
    assert f"http://localhost:{port}" in text


def test_the_addresses_it_says_to_change_for_a_closed_network_are_in_the_files_it_names():
    text = about()
    assert "<code>web/python-boot.js</code> (Pyodide)" in text
    assert "<code>web/charts.js</code> (Plotly.js)" in text
    assert "<code>wheels/manifest.json</code> (the PyPI packages, under <code>on_demand</code>)" in text
    assert "cdn.jsdelivr.net/pyodide" in source("python-boot.js")
    assert "cdn.jsdelivr.net/npm/plotly.js" in source("charts.js")
    # The worker installs what the manifest lists under on_demand, from the addresses it gives.
    assert "exact: manifest.on_demand?.openpyxl" in source("python-boot.js")
    assert "exact: manifest.on_demand?.plotly" in source("python-boot.js")
    assert '"on_demand": exact_files(' in source_of("scripts/build_web_app.py")
    for file in ("offline.js", "sw.js"):  # the copy for use without a network reads the first two addresses there
        assert f"<code>web/{file}</code>" in text
        assert "cdn.jsdelivr.net/pyodide" in source(file)
        assert "cdn.jsdelivr.net/npm/plotly.js" in source(file)


def test_it_writes_no_version_into_the_page():
    """The versions come from the files the app loads, so the page cannot fall behind them."""
    runtime = json.loads((WEB / "runtime.json").read_text(encoding="utf-8"))
    text = source("technical-details-how-factorial-works.html")
    assert runtime["pyodide"] not in text
    for pinned in runtime["micropip"]:
        assert pinned.split("==")[1] not in text, pinned


def test_what_it_says_of_the_study_file_is_what_study_file_js_writes():
    """The format and version in its example are study-file.js's, and it links nowhere the page does not."""
    code = source("study-file.js")
    form = re.search(r'export const FILE_FORMAT = "([^"]+)";', code)
    version = re.search(r"export const FILE_VERSION = (\d+);", code)
    assert form
    assert version
    assert f'"format": "{form.group(1)}"' in about()
    assert f'"version": {version.group(1)},' in about()
    assert '<a href="#h-file">the study file</a>' in about(), "Your studies points to it"
