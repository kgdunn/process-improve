"""Write a word of factors, the product of their columns, in the one form the package uses (#1595).

When every factor name is a single character the names are written side by side, the textbook
form (``ABD``, ``D=AB``). Otherwise they are joined with ``:``, the form a model formula uses
(``Temp:Feed``): names side by side could not be read back with certainty.
"""

from collections.abc import Iterable, Sequence

#: The longest defining relation the package lists: 24 generators. The list doubles with each generator: 22 took
#: 1.7 GB and 43 s, so 25 would take about 14 GB. A longer relation is refused, not left to run out of memory.
MAX_RELATION_WORDS = 2**24 - 1


def joined(parts: Iterable[str], factor_names: Sequence[str]) -> str:
    """Join the names of a word's factors in the form the design's names call for."""
    return ("" if all(len(name) == 1 for name in factor_names) else ":").join(parts)
