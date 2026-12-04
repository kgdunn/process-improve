"""How ``evaluate_design`` writes the aliases of a regular fraction (#1595).

Each set of aliased effects is listed once, each alias is signed against the effect it is listed
under, a chain reaches interactions of ``max_alias_order`` factors, and longer factor names are
joined with ``:`` so that a word can be read back.
"""

import itertools
import re

import pandas as pd
import pytest

from process_improve.experiments import Factor, evaluate_design, generate_design


def _half(generators: list[str], names: str = "ABCDE"):
    return generate_design(
        [Factor(name=n, low=-1, high=1) for n in names], design_type="fractional_factorial", generators=generators
    )


def _terms(chain: str) -> list[tuple[int, str]]:
    """Split ``A = BD - CE`` into the signed words of its right side: ``[(1, "BD"), (-1, "CE")]``."""
    right = chain.split(" = ")[1]
    return [
        (-1 if sign == "-" else 1, word) for sign, word in re.findall(r"(-?)\s*([A-Z:a-z]+)", right.replace("+ ", ""))
    ]


@pytest.mark.parametrize("generators", [["D=AB", "E=-AC"], ["D=-ABC", "E=AB"], ["E=ABCD"]])
def test_every_signed_alias_is_the_column_of_its_effect(generators: list[str]) -> None:
    """Each alias, sign and all, is the same column of runs as the effect it is listed under."""
    design = _half(generators)
    runs = design.design[list("ABCDE")].astype(float)
    chains = evaluate_design(design, metric="alias_structure", max_alias_order=5)["alias_structure"]
    assert chains
    for chain in chains:
        effect = runs[list(chain.split(" = ")[0])].prod(axis=1)
        for sign, word in _terms(chain):
            assert (effect == sign * runs[list(word)].prod(axis=1)).all(), chain


def test_each_set_of_aliases_is_listed_once() -> None:
    """In a 2^(5-2) every main effect and two-factor interaction appears in exactly one chain."""
    chains = evaluate_design(_half(["D=AB", "E=-AC"]), metric="alias_structure")["alias_structure"]
    assert chains[:3] == ["A = BD - CE", "B = AD - CDE", "C = -AE - BDE"]
    words = [w for chain in chains for w in [chain.split(" = ")[0]] + [w for _, w in _terms(chain)]]
    low_order = ["".join(c) for k in (1, 2) for c in itertools.combinations("ABCDE", k)]
    assert all(words.count(w) == 1 for w in low_order)


def test_max_alias_order_limits_the_listed_interactions() -> None:
    """With ``max_alias_order=2`` no three-factor interaction is listed, and none is lost below it."""
    design = _half(["D=AB", "E=-AC"])
    short = evaluate_design(design, metric="alias_structure", max_alias_order=2)["alias_structure"]
    assert short[:3] == ["A = BD - CE", "B = AD", "C = -AE"]
    assert all(len(word) <= 2 for chain in short for _, word in _terms(chain))
    assert evaluate_design(design, metric="alias_structure", max_alias_order=1)["alias_structure"] == []


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "3"])
def test_max_alias_order_must_be_a_whole_number_of_factors(bad: object) -> None:
    with pytest.raises(ValueError, match="max_alias_order"):
        evaluate_design(_half(["E=ABCD"]), metric="alias_structure", max_alias_order=bad)  # type: ignore[arg-type]


def test_a_design_given_as_runs_is_listed_as_its_generators_are() -> None:
    """Read from the runs alone, the chains are the ones the generators give."""
    design = _half(["D=AB", "E=-AC"])
    from_runs = evaluate_design(pd.DataFrame(design.design[list("ABCDE")]), metric="alias_structure")
    assert from_runs["alias_structure"] == evaluate_design(design, metric="alias_structure")["alias_structure"]


def test_longer_names_are_joined_with_a_colon_and_read_back() -> None:
    """``Time=Temp*Feed*Speed`` is written ``Time=Temp:Feed:Speed``, in the chains and the defining relation."""
    design = _half(["Time=Temp*Feed*Speed"], names=["Temp", "Feed", "Speed", "Time"])  # type: ignore[arg-type]
    assert design.metadata["generators_used"] == ["Time=Temp:Feed:Speed"]
    found = evaluate_design(design, metric=["alias_structure", "defining_relation", "resolution"])
    assert found["defining_relation"] == ["I=Temp:Feed:Speed:Time"]
    assert found["alias_structure"][0] == "Temp = Feed:Speed:Time"
    assert "Temp:Feed = Speed:Time" in found["alias_structure"]
    assert found["resolution"] == 4


def test_one_letter_names_keep_the_textbook_form() -> None:
    design = _half(["E=ABCD"])
    assert design.metadata["generators_used"] == ["E=ABCD"]
    assert evaluate_design(design, metric="defining_relation")["defining_relation"] == ["I=ABCDE"]


@pytest.mark.parametrize(("given", "written"), [("D=A*B*C", "D=ABC"), ("D=-A:B:C", "D=-ABC"), ("D = AB", "D=AB")])
def test_a_generator_may_be_written_with_stars_or_colons(given: str, written: str) -> None:
    design = _half([given], names="ABCD")
    assert design.metadata["generators_used"] == [written]
