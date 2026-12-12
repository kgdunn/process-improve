"""The page for an IT or security review says what the repository does.

``docs/security.rst`` and its questionnaire, ``docs/_static/security-questionnaire.csv``, are read by a
reviewer who decides on them whether a company may use the software. Each number and each name they state
is held here to the file that makes it true, so the page cannot fall behind the code.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs" / "security.rst").read_text(encoding="utf-8")
QUESTIONNAIRE = ROOT / "docs" / "_static" / "security-questionnaire.csv"


def source(path: str) -> str:
    """Return a file of the repository as text."""
    return (ROOT / path).read_text(encoding="utf-8")


def rows() -> list[dict[str, str]]:
    """Return the questionnaire's rows, each by its column's name."""
    with QUESTIONNAIRE.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def answer(question: str) -> str:
    """Return the answer to the one question that starts with ``question``."""
    (row,) = [row for row in rows() if row["Question"].startswith(question)]
    return row["Answer"]


def test_every_question_is_answered_and_every_file_it_names_exists():
    asked = rows()
    assert list(asked[0]) == ["Topic", "Question", "Answer", "Where to check"]
    assert len({row["Question"] for row in asked}) == len(asked), "no question twice"
    for row in asked:
        assert row["Topic"], row
        assert row["Question"].endswith("?"), row["Question"]
        assert row["Answer"].endswith("."), row["Question"]
        for where in filter(None, row["Where to check"].split(", ")):
            assert where.startswith("https://") or (ROOT / where).is_file(), f"{row['Question']}: {where}"
    named = re.findall(r"``([\w./-]+\.(?:yml|caddy|md|ini|py))``", PAGE)
    assert named, "the page names the files that show its statements"
    for path in named:
        assert (ROOT / path).is_file(), path


def test_the_page_shows_the_file_it_offers_to_download():
    """One file is the questionnaire: a second copy of an answer on the page would drift from it."""
    file = "_static/security-questionnaire.csv"
    assert f".. questionnaire:: {file}" in PAGE
    assert f"<{file}>`" in PAGE, "offered to download"
    assert '"questionnaire",' in source("docs/conf.py"), "the directive that shows it is loaded"
    assert len({row["Topic"] for row in rows()}) == 5, "data, access, software, vulnerabilities and the vendor"


def test_it_says_there_is_no_account_and_why():
    """The project wants to know as little of its users as makes a useful tool. It makes no promise for all time."""
    said = " ".join(PAGE.split())
    assert "**There is no account.**" in said
    assert "never will" not in said.lower(), "what a later feature may need is not promised away"
    assert "as little about the people who use it as it can, and only as much as makes a useful tool" in said
    assert "the app has no accounts." in answer("How do users sign in")
    features = " ".join(source("web/FEATURES.md").split())
    assert "**No account.** Nothing to install and nothing to sign up for" in features
    assert "<li>Free. No install, no account.</li>" in source("web/index.html"), "a first visit is told so"


def test_the_answers_that_say_no_are_on_the_page_too():
    """A reviewer who reads only the top must meet what is not offered."""
    for question in (
        "Has a third party tested",
        "Do you hold SOC 2",
        "Is there a support contract",
        "Is there a warranty",
    ):
        assert answer(question).startswith("No."), question
    said = " ".join(PAGE.split())
    for missing in ("a support contract", "a service level", "a third-party penetration test", "SOC 2 or ISO 27001"):
        assert missing in said, missing
    assert "One person maintains the project" in said
    assert answer("Who maintains it").startswith("One maintainer")


def test_the_hosts_a_page_may_reach_are_those_of_its_content_security_policy():
    policy = re.search(r'Content-Security-Policy "([^"]+)"', source("deploy/factorial/factorial.caddy"))[1]
    hosts = sorted({"factori.al", *re.findall(r"https://([\w.-]+)", policy)})
    assert hosts == ["cdn.jsdelivr.net", "factori.al", "files.pythonhosted.org", "pypi.org"]
    listed = answer("Which hosts must our firewall allow")
    assert sorted(re.findall(r"[\w-]+(?:\.[\w-]+)+", listed)) == hosts
    assert sorted(re.findall(r"``([\w.-]+\.(?:al|net|org))``", PAGE)) == hosts
    assert "The page can reach four hosts and no other" in PAGE


def test_what_it_says_of_the_server_is_what_the_server_does():
    caddy = source("deploy/factorial/factorial.caddy")
    assert 'Strict-Transport-Security "max-age=31536000"' in caddy, "one year"
    assert "Strict-Transport-Security for one year" in answer("Is traffic encrypted")
    assert "for 366 days" in caddy
    assert "first 24 bits of IPv4, 48 of IPv6" in caddy
    assert "kept for 366 days" in answer("How long is anything kept")
    assert "24 bits of IPv4, 48 of IPv6" in answer("Which personal data")
    assert re.search(r"^EXPIRY_DAYS = 30$", source("deploy/factorial/encrypted_study_locker.py"), re.MULTILINE)
    assert "nobody changes for 30 days is removed" in answer("How long is anything kept")
    assert '{ name: "AES-GCM", length: 256 }' in source("web/locker.js")
    assert "AES-GCM, 256 bits" in answer("Can you read a study")
    assert "SHA-384" in source("web/charts.js")
    assert "SHA-384" in answer("Is the code the browser downloads")


def test_what_it_says_of_a_second_opinion_is_what_the_page_and_the_relay_do():
    """The one place a document goes to a language model is said at the top, and in each answer it changes."""
    said = " ".join(PAGE.split())
    assert "**One page sends a document to a language model, when its user asks.**" in said
    assert "Nothing else on the site calls an AI service." in said
    form = " ".join(source("web/second-opinion/index.html").split())
    assert 'id="review-it">Review my report</button>' in form
    assert 'on "Review my report" the text goes through the site\'s server to Anthropic' in said
    assert "We keep no copy." in form
    assert '<input type="checkbox" id="updates" name="updates" aria-describedby' in form, "not ticked until ticked"
    box = re.search(r'name="updates" [^>]*> (.+?)</label>', form)[1]
    assert box == "Keep me up to date"
    assert f'box "{box}", which is not ticked until they tick it' in said
    assert f'""{box}"", which is not ticked until they tick it' in source("docs/_static/security-questionnaire.csv")
    relay = source("deploy/factorial/review_relay.py")
    assert "if updates:  # the code proved the address\n            self.subscribe(to)" in relay, "the one address kept"
    assert "The server keeps no copy of the text." in said
    assert "write_text" not in relay.partition("def start(")[2].partition("def advance(")[0], "no report is written"

    assert "import anthropic" in relay, "the provider the page names"
    assert re.search(r"^PER_MAILBOX = 1$", relay, re.MULTILINE)
    assert "to count one review a day" in answer("Which personal data")
    assert "blake2b(mailbox(to).encode(), key=self.key" in relay, "a keyed hash of the address"
    for question in ("Where is our data processed", "Does any of our data leave", "How long is anything kept"):
        assert "Second opinion" in answer(question), question
    assert "goes to Anthropic" in answer("Which third parties")
    assert answer("Is our data sent to an AI model").startswith("Only the text of a report")


def test_what_it_says_of_a_release_is_what_the_workflow_does():
    publish = source(".github/workflows/publish.yml")
    triggers = publish[publish.index("\non:\n") : publish.index("\npermissions:")]
    assert 'tags:\n      - "v*"' in triggers, "a version tag"
    assert "branches" not in triggers, "and no branch: a merge publishes nothing"
    assert "attestations: true" in publish
    assert "password" not in publish, "trusted publishing: no stored password"
    assert "cyclonedx-py environment" in publish
    assert 'gh release upload "${TAG}" sbom/sbom-*.cdx.json' in publish
    signed = answer("How is a release built and signed")
    for said in ("version tag", "trusted publishing", "no stored password", "sigstore attestation (PEP 740)"):
        assert said in signed, said
    assert "CycloneDX" in answer("Is there a software bill of materials")


def test_what_it_says_of_scanning_updates_and_tests_is_what_the_workflows_do():
    codeql = source(".github/workflows/codeql.yml")
    assert "language: [python, javascript-typescript]" in codeql
    for trigger in ("pull_request:", "push:", "cron:"):
        assert trigger in codeql, trigger
    dependabot = source(".github/dependabot.yml")
    assert sorted(re.findall(r'package-ecosystem: "([\w-]+)"', dependabot)) == ["github-actions", "pip"]
    assert dependabot.count('interval: "weekly"') == 2
    tests = source(".github/workflows/run-tests.yml")
    assert 'python-version: ["3.11", "3.12", "3.13", "3.14"]' in tests
    for system in ("ubuntu-latest", "windows-latest", "macos-latest"):
        assert system in tests, system
    gate = re.search(r"--cov-fail-under (\d+)", source("pytest.ini"))[1]
    tested = answer("How is a change tested")
    assert "Python 3.11 to 3.14" in tested
    assert f"Coverage below {gate}% fails" in tested
    assert f"a coverage gate of {gate}%" in PAGE
    assert "cron:" in source(".github/workflows/mutation.yml")
    assert 'requires-python = ">=3.11"' in source("pyproject.toml")


def test_what_it_says_of_reports_and_the_license_is_what_the_policy_and_the_license_say():
    policy = source("SECURITY.md")
    for said in ("within 7 days", "within 14 days", "no long-term-support"):
        assert said in " ".join(policy.split()), said
    reported = answer("How do we report a vulnerability")
    assert "acknowledged within 7 days and assessed within 14" in reported
    assert "There is no long-term-support version" in answer("Which versions get security fixes")
    assert source("LICENSE").startswith("MIT License")
    assert answer("What is the license").startswith("MIT.")


@pytest.mark.parametrize("path", ["README.md", "SECURITY.md"])
def test_the_readme_and_the_policy_lead_to_the_page(path: str):
    assert "docs/security.rst" in source(path)
