# (c) Kevin Dunn, 2010-2026. MIT License.

"""A three-level screening design that fits the full quadratic model in any five of its factors.

Xu, Cheng and Wu's (2004) design has 27 runs and 13 three-level factors. Every pair of its columns holds
each of the nine pairs of levels three times, and every choice of five factors fits the full quadratic
model (21 terms in 27 runs). It is stored as Box and Draper (2007) print it in Table 15.10, at the levels
-1, 0 and +1.

References
----------
Box, G. E. P. and Draper, N. R. (2007). *Response Surfaces, Mixtures, and Ridge Analyses*, 2nd
edition, Wiley. Section 15.5, Table 15.10.

Xu, H., Cheng, S.-W. and Wu, C. F. J. (2004). Optimal projective three-level designs for factor
screening and interaction detection. *Technometrics*, 46(4), 280-292.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from process_improve.experiments.factor import Factor

#: Box and Draper's Table 15.10, a run per row and a factor per column: "-" is -1, "0" is 0 and "+" is +1.
_XU_CHENG_WU_27 = (
    "-----0+------",
    "-00+++++++0--",
    "-+++0+0---0+0",
    "--00+0-00-000",
    "-0++-00000+-+",
    "-+--++-+00-++",
    "---0--0+++++0",
    "-0+00---+0-0-",
    "-+0-0-+0-++0+",
    "0-0+00-+-0++-",
    "00--0+-0+-+-0",
    "0+0+----0+--0",
    "0-+++-+0+--++",
    "00-000+-0+0++",
    "0+-0+-00-00--",
    "0-0--+0-+000+",
    "00+-+00+-+-00",
    "0++0-+++0-+0-",
    "+--+0+000+-0-",
    "+00-+-0-0-++-",
    "+++--0-0++0+-",
    "+-+0++---++-+",
    "+000-++0-0-+0",
    "++-++0+-+0+00",
    "+-+-0-++000-0",
    "+0-+---+--00+",
    "++00000++---+",
)
#: The most factors whose every choice fits the full quadratic model: in six it has 28 terms, one more than the runs.
_QUADRATIC_PROJECTION = 5


def dispatch_three_level_screening(factors: list[Factor]) -> tuple[np.ndarray, dict]:
    """Generate Xu, Cheng and Wu's 27-run three-level screening design for ``generate_design``.

    The factors take the first ``k`` of the 13 columns of Box and Draper's Table 15.10, in order. Any
    five of them, or all of them when there are five or fewer, fit the full quadratic model.

    Parameters
    ----------
    factors : list[Factor]
        The factors, 1 to 13.

    Returns
    -------
    tuple[np.ndarray, dict]
        The coded design, 27 runs at -1, 0 and +1, and metadata: ``construction``, ``source`` and
        ``quadratic_projection``, the number of factors in which every choice fits the full quadratic model.

    Raises
    ------
    ValueError
        For more than 13 factors.
    """
    n_columns = len(_XU_CHENG_WU_27[0])
    if len(factors) > n_columns:
        raise ValueError(
            f"The three-level screening design of Xu, Cheng and Wu (2004) has {n_columns} columns; got "
            f"{len(factors)} factors. Use 'dsd' or 'omars' for more."
        )
    levels = {"-": -1.0, "0": 0.0, "+": 1.0}
    coded = np.array([[levels[symbol] for symbol in row[: len(factors)]] for row in _XU_CHENG_WU_27])
    return coded, {
        "construction": "xu_cheng_wu_2004",
        "source": "Box and Draper (2007), Table 15.10",
        "quadratic_projection": min(len(factors), _QUADRATIC_PROJECTION),
    }
