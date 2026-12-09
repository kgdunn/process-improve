"""``deploy/factorial/setup.sh``: what it says is left to do for Caddy, once it has installed the server's files.

The script itself needs root and a server. Its last words come from one function, ``caddy_next``, which
reads the Caddyfile it is given: these tests run that function, as the script wrote it, on Caddyfiles
of their own. They run ``review_budgeted`` the same way, which decides whether the review relay is started.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

SETUP = Path(__file__).resolve().parents[2] / "deploy" / "factorial" / "setup.sh"
IMPORT = "import /etc/caddy/factorial.caddy\n"

SH = shutil.which("sh")
pytestmark = pytest.mark.skipif(SH is None, reason="the server's setup script is run by sh")


def run(function: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run one function of the script, as the script wrote it, with these arguments."""
    setup = SETUP.read_text(encoding="utf-8")
    body = re.search(rf"^{function}\(\) \{{\n.+?^\}}\n", setup, flags=re.MULTILINE | re.DOTALL)[0]
    command = [SH, "-c", f'set -eu\n{body}{function} "$@"\n', "sh", *arguments]
    return subprocess.run(command, capture_output=True, encoding="utf-8", check=False)  # noqa: S603


def said(tmp_path: Path, caddyfile: str | None, block: str) -> str:
    """Run ``caddy_next`` on a Caddyfile holding this text (None: there is no file), and return what it says."""
    path = tmp_path / "Caddyfile"
    if caddyfile is not None:
        path.write_text(caddyfile, encoding="utf-8")
    done = run("caddy_next", str(path), block)
    assert done.returncode == 0, done.stderr
    return done.stdout.replace(str(path), "Caddyfile")


def test_a_first_setup_says_what_to_put_in_the_caddyfile_and_to_reload(tmp_path):
    for caddyfile in (None, "factori.al {\n\treverse_proxy localhost:8000\n}\n"):
        words = said(tmp_path, caddyfile, "changed")
        assert "replace the whole factori.al { ... } block" in words
        assert words.endswith("sudo caddy validate --config Caddyfile && sudo systemctl reload caddy\n")


@pytest.mark.parametrize("off", ["{\n\tadmin off\n}\n", "{\n    admin   off\n}\n"])
def test_a_caddyfile_that_turns_the_admin_endpoint_off_is_restarted(tmp_path, off):
    """A reload asks Caddy through that endpoint, and fails without it; the site's other servers stay up."""
    words = said(tmp_path, off + IMPORT, "changed")
    assert "sudo systemctl restart caddy\n" in words
    assert "reload" not in words
    assert "the server's other sites drop for a second" in words


def test_an_admin_endpoint_only_named_in_a_comment_is_reloaded(tmp_path):
    commented = "# admin off, once\n{\n\tadmin localhost:2019\n}\n"
    assert "systemctl reload caddy" in said(tmp_path, commented + IMPORT, "changed")


def test_run_again_with_the_same_block_it_asks_nothing_of_caddy(tmp_path):
    """The usage report or the relay is what changed: Caddy reads nothing new, so it is left alone."""
    words = said(tmp_path, "{\n\tadmin off\n}\n" + IMPORT, "same")
    assert words == "Caddy already serves the site with this block: nothing to do there.\n"


def test_run_again_with_a_new_block_it_names_the_command_and_no_edit(tmp_path):
    words = said(tmp_path, IMPORT, "changed")
    assert "replace the whole" not in words
    assert words.endswith("sudo systemctl reload caddy\n")


def test_the_script_compares_the_block_before_it_installs_it():
    setup = SETUP.read_text(encoding="utf-8")
    steps = [
        'cmp -s "$here/factorial.caddy"',
        'install -o root -g root -m 644 "$here/factorial.caddy"',
        'caddy_next /etc/caddy/Caddyfile "$block"',
    ]
    places = [setup.index(step) for step in steps]
    assert places == sorted(places)


@pytest.mark.parametrize(
    ("settings", "started"),
    [
        (None, False),  # no file: the relay was never set up
        ("REVIEW_DAILY_DOLLARS=0\n", False),  # the example's value
        ("REVIEW_DAILY_DOLLARS=\n", False),
        ("REVIEW_DAILY_DOLLARS=0.00\n", False),
        ("# REVIEW_DAILY_DOLLARS=5\nREVIEW_DAILY_DOLLARS=0\n", False),
        ("REVIEW_DAILY_DOLLARS=5\n", True),
        ("REVIEW_DAILY_DOLLARS=10\n", True),
        ("REVIEW_DAILY_DOLLARS=0.50\n", True),
        ("REVIEW_DAILY_DOLLARS=2.05\n", True),
    ],
)
def test_the_review_relay_starts_only_with_a_days_budget_above_zero(tmp_path, settings, started):
    """At 0 the relay would take no report, and before its mail settings are filled in it could not start."""
    path = tmp_path / "review.env"
    if settings is not None:
        path.write_text(settings, encoding="utf-8")
    assert (run("review_budgeted", str(path)).returncode == 0) is started


def test_the_example_settings_keep_second_opinion_closed(tmp_path):
    example = SETUP.with_name("review.env.example")
    assert run("review_budgeted", str(example)).returncode != 0
    setup = SETUP.read_text(encoding="utf-8")
    assert '[ -e /etc/factorial/review.env ] || install -o root -g root -m 600 "$here/review.env.example"' in setup
    assert "[ -e /etc/factorial/model-key ] || install -o root -g root -m 600 /dev/null" in setup, "only root reads it"


def test_the_server_runs_the_sdk_the_tests_run_at_its_lowest():
    """The 3.11 rows of CI install the lowest version ``pyproject.toml`` allows: the one the server is given."""
    [pinned] = re.findall(r'^review_sdk="anthropic==([0-9.]+)"$', SETUP.read_text(encoding="utf-8"), flags=re.MULTILINE)
    project = (SETUP.parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    assert re.findall(r'^\s*"anthropic>=([0-9.]+)",$', project, flags=re.MULTILINE) == [pinned]
