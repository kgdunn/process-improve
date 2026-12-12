"""Write a word of factors, the product of their columns, in the one form the package uses (#1595).

When every factor name is a single character the names are written side by side, the textbook
form (``ABD``, ``D=AB``). Otherwise they are joined with ``:``, the form a model formula uses
(``Temp:Feed``): names side by side could not be read back with certainty.
"""

import math
from collections import Counter
from collections.abc import Iterable, Sequence

#: The longest defining relation the package lists: 24 generators. The list doubles with each generator: 22 took
#: 1.7 GB and 43 s, so 25 would take about 14 GB. A longer relation is refused, not left to run out of memory.
MAX_RELATION_WORDS = 2**24 - 1


def joined(parts: Iterable[str], factor_names: Sequence[str]) -> str:
    """Join the names of a word's factors in the form the design's names call for."""
    return ("" if all(len(name) == 1 for name in factor_names) else ":").join(parts)


def codeword_weights(columns: Sequence[int], n_base: int) -> Counter[int]:
    """Return how many codewords of each weight the columns of a two-level fraction span.

    Each column is a mask of the ``n_base`` base factors whose product it is. For every vector
    ``u`` of base factors, the codeword's weight is the number of columns with an odd number of
    factors in common with ``u``.
    """
    return Counter(sum((u & column).bit_count() & 1 for column in columns) for u in range(2**n_base))


def words_of_length(weights: Counter[int], n_factors: int, length: int) -> int:
    """Return the number of defining words of ``length`` letters, from :func:`codeword_weights`, without listing them.

    The defining words are the words of the dual of the code the columns span. By the MacWilliams
    identities their number of each length is ``sum(K(w))`` over the codewords, over their number,
    with ``K`` the Krawtchouk polynomial of degree ``length`` at weight ``w``. Exact integers, so the
    count holds for any number of factors; the work grows with the runs, not the words.
    """
    total = sum(
        n * sum((-1) ** i * math.comb(w, i) * math.comb(n_factors - w, length - i) for i in range(length + 1))
        for w, n in weights.items()
    )
    return total // sum(weights.values())
