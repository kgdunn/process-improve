"""Show a questionnaire kept as one CSV file as questions and answers, under their topics.

``docs/security.rst`` offers the security questionnaire as a file to download, so that a
reviewer can paste its answers into a form of their own. The same file is what the page shows:
two copies of an answer would drift apart. As a table its four columns did not fit the page,
so each topic is a heading and each row a question with its answer under it, at the page's
full width.

The file has the columns ``Topic``, ``Question``, ``Answer`` and ``Where to check``. The last
holds addresses and files of the repository, separated by a comma and a space: a file is
shown as a link to it on GitHub.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective

REPOSITORY = "https://github.com/kgdunn/process-improve/blob/main/"


def checked(places: str) -> nodes.paragraph:
    """Return the line that says where an answer can be checked, each place a link."""
    line = nodes.paragraph("", "Check: ", classes=["questionnaire-check"])
    for i, place in enumerate(places.split(", ")):
        if i:
            line += nodes.Text(", ")
        if place.startswith("https://"):
            line += nodes.reference("", place, refuri=place)
        else:
            line += nodes.reference("", "", nodes.literal(text=place), refuri=REPOSITORY + place)
    return line


class Questionnaire(SphinxDirective):
    """``.. questionnaire:: file.csv``: the file's rows, as questions and answers under their topics."""

    required_arguments = 1

    def run(self) -> list[nodes.Node]:
        """Read the file, relative to the page, and return a heading and a list for each topic."""
        _, path = self.env.relfn2path(self.arguments[0])
        self.env.note_dependency(path)
        with Path(path).open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        shown: list[nodes.Node] = []
        for topic in dict.fromkeys(row["Topic"] for row in rows):  # each topic once, in the file's order
            answers = nodes.definition_list(classes=["questionnaire"])
            for row in (row for row in rows if row["Topic"] == topic):
                answer = nodes.definition("", nodes.paragraph(text=row["Answer"]))
                if row["Where to check"]:
                    answer += checked(row["Where to check"])
                answers += nodes.definition_list_item("", nodes.term(text=row["Question"]), answer)
            shown += [nodes.rubric(text=topic), answers]
        return shown


def setup(app: Sphinx) -> dict[str, Any]:
    """Register the directive."""
    app.add_directive("questionnaire", Questionnaire)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
