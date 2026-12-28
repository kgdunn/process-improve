"""Record what the library finds for each number of the reference catalog that differs from its source.

A check with a ``disagreement`` holds the library's own value in ``found``, written to the digits the source prints, and
``tests/test_reference_catalogue.py`` holds the library to it. This script works each one out and writes it on the line
after the ``disagreement``; no other line of a data file changes. Run it for a new case, or when a change of the
library moves one of these numbers and the new value is the right one. Read the diff before you commit it.

Run from the repository root, for every source or for those named::

    uv run python scripts/catalogue_found.py [source ...]
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Iterator
from decimal import Decimal
from unittest import mock

from process_improve.experiments import reference_catalogue

LINE = re.compile(r'(\s*)"disagreement": ".*",')
#: A value found, the text it is compared with, and how the check relaxes the comparison.
Number = tuple[float, str, dict[str, object]]
Fits = reference_catalogue._Fits


def compared(entry: dict, expected: dict, check: dict, fits: Fits) -> tuple[str, bool, list[Number]]:
    """Work a check out: the text reported, whether it agrees with the source, and each number compared on the way.

    There is no number for a check of a text or a list, one for most checks, and one an entry for a matrix.
    """
    agrees = reference_catalogue._agrees
    numbers: list[Number] = []

    def note(found: float, printed: str, **rule: object) -> bool:
        numbers.append((float(found), printed, rule))
        return True  # so that a matrix is compared to its last entry

    with mock.patch.object(reference_catalogue, "_agrees", note):
        text, same = reference_catalogue._reproduce(entry, expected, check, fits)
    same = same and all(agrees(found, printed, **rule) for found, printed, rule in numbers)
    if "data_rounding" in check:  # it moves the value towards the printed one: read the value itself
        numbers.clear()
        with mock.patch.object(reference_catalogue, "_agrees", note):
            reference_catalogue._reproduce(entry, expected, {**check, "data_rounding": None}, fits)
    return text, same, numbers


def written(number: Number) -> str:
    """Write a value found to the digits of the text it is compared with, or the decimals the check asks for if more.

    A value that is 0 at those digits and is not 0 is written to three figures.
    """
    found, printed, rule = number
    if not math.isfinite(found):
        raise ValueError(f"The library finds no number to compare with the printed {printed!r}.")
    if rule.get("expression"):  # arithmetic prints no digits of its result
        return f"{found:.6g}"
    exponent = int(Decimal(reference_catalogue._number(printed)[1]).as_tuple().exponent)
    if rule.get("decimals") is not None:
        exponent = min(exponent, -rule["decimals"])
    # Twelve figures first: a value halfway between two texts is then written the same on every processor.
    value = Decimal(f"{found:.12g}")
    text = value.quantize(Decimal(1).scaleb(exponent))
    if not text and abs(value) > Decimal("1e-9").scaleb(exponent):
        # Nothing is left of the value at the source's digits (6.25 beside a printed 2.11E+05, which would hold any
        # value within 500 of 0): three figures hold it. Rounding error about 0 is below the level and stays 0.
        text = value.quantize(Decimal(1).scaleb(value.adjusted() - 2))
    return str(text or abs(text))  # 0, not -0


def recorded(expected: dict, check: dict, text: str, numbers: list[Number]) -> str | list:
    """Return what ``found`` holds: a number as text, a matrix as lists of them, or the text of a check of words."""
    values = map(written, numbers)

    def shaped(printed: str | list) -> str | list:
        return [shaped(entry) for entry in printed] if isinstance(printed, list) else next(values)

    return shaped(check.get("printed", expected["value"])) if numbers else text


def differing(node: object) -> Iterator[dict]:
    """Yield each check with a ``disagreement``, in the order of the file."""
    if isinstance(node, dict) and node.get("disagreement"):
        yield node
    elif isinstance(node, (dict, list)):
        for part in node.values() if isinstance(node, dict) else node:
            yield from differing(part)


def with_found(lines: list[str], values: list[str | list]) -> list[str]:
    """Return a data file's lines with each value on the line after its ``disagreement``, in place of one there."""
    remaining, out = iter(values), []
    for line in lines:
        if line.lstrip().startswith('"found": '):
            continue
        out.append(line)
        if match := LINE.fullmatch(line):
            out.append(f'{match[1]}"found": {json.dumps(next(remaining), ensure_ascii=False)},')
    if next(remaining, None) is not None:
        raise ValueError("Put each disagreement on a line of its own, with its cause on the next one.")
    return out


def main(sources: list[str]) -> None:
    """Write the ``found`` of every check that differs, in the files of the sources named or in all of them."""
    for path in sorted(reference_catalogue._CATALOGUE_DIR.glob("*.json")):
        if path.name == reference_catalogue._TOPICS_FILE or (sources and path.stem not in sources):
            continue
        text = path.read_text(encoding="utf-8")
        data, fits, found = json.loads(text), reference_catalogue._Fits(), {}
        for entry in [*data["experiments"], *data.get("designs", [])]:
            for expected in entry["expected"]:
                for check in reference_catalogue._checks(expected):
                    if check.get("disagreement"):
                        result, _, numbers = compared(entry, expected, check, fits)
                        found[id(check)] = recorded(expected, check, result, numbers)
        new = "\n".join(with_found(text.split("\n"), [found[id(check)] for check in differing(data)]))
        if new != text:
            path.write_text(new, encoding="utf-8", newline="\n")
        print(f"{path.stem}: {len(found)} numbers that differ{'' if new == text else ', file written'}")


if __name__ == "__main__":
    main(sys.argv[1:])
