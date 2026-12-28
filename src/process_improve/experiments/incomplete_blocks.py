# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Balanced incomplete block designs: construct them, and the intrablock, interblock and combined estimates.

In a balanced incomplete block design (BIBD) each of :math:`b` blocks holds :math:`k` of the
:math:`a` treatments, each treatment appears :math:`r` times and each pair of treatments shares
:math:`\lambda` blocks. A treatment total then carries the effects of the blocks it fell in, so the
treatments are compared within blocks (Montgomery, section 4.4; Yates 1940):

- the adjusted treatment total :math:`Q_i = y_{i.} - \tfrac{1}{k}\sum_j n_{ij}\,y_{.j}` removes them,
  with :math:`n_{ij}` 1 when treatment :math:`i` is in block :math:`j`;
- the intrablock estimate of the treatment effect is :math:`\hat\tau_i = k Q_i/(\lambda a)`, and the
  adjusted treatment sum of squares :math:`k\sum_i Q_i^2/(\lambda a)`.

When the blocks are a random sample, the block totals also carry information about the
treatments, Yates's *recovery of interblock information*:

- the interblock estimate :math:`\tilde\tau_i = [\sum_j n_{ij}\,y_{.j} - k r \bar y_{..}]/(r - \lambda)`;
- the combined estimate weights the two by their variances,

  .. math::

      \tau_i^* = \frac{k Q_i (\sigma^2 + k\sigma_\beta^2) + \left(\sum_j n_{ij}\,y_{.j}
                 - k r \bar y_{..}\right)\sigma^2}{(r - \lambda)\sigma^2 + \lambda a (\sigma^2 + k\sigma_\beta^2)},

  with :math:`\sigma^2` the intrablock mean square for error and
  :math:`\hat\sigma_\beta^2 = [MS_\text{blocks (adjusted)} - MS_E](b - 1)/[a(r - 1)]`, taken as 0
  when it comes out negative.

Examples
--------
Montgomery's Example 4.5, four catalysts in four batches of three:

>>> import pandas as pd
>>> runs = pd.DataFrame({
...     "catalyst": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
...     "batch": [1, 2, 4, 2, 3, 4, 1, 2, 3, 1, 3, 4],
...     "time": [73, 74, 71, 75, 67, 72, 73, 75, 68, 75, 72, 75],
... })
>>> found = bibd_analysis(runs, "catalyst", "batch", "time")
>>> found["concurrences"], {t: round(v, 2) for t, v in found["interblock_effects"].items()}
(2, {'1': 10.5, '2': -3.5, '3': -0.5, '4': -6.5})
"""

from __future__ import annotations

import functools
import itertools
import math
import numbers
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from process_improve._random import check_random_state
from process_improve.experiments._finite_fields import _field_tables, prime_power


def bibd_analysis(data: pd.DataFrame, treatment: str, block: str, response: str) -> dict[str, Any]:
    r"""Analyze a balanced incomplete block design: intrablock, interblock and combined treatment estimates.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per run.
    treatment : str
        The column of the treatment labels.
    block : str
        The column of the block labels.
    response : str
        The column of the response.

    Returns
    -------
    dict[str, Any]
        The design's ``n_treatments`` (a in Montgomery's notation), ``n_blocks`` (b), ``block_size``
        (k), ``replicates`` (r, the runs of each treatment), ``concurrences`` (lambda, the blocks each
        pair of treatments shares) and ``n_runs`` (N); by treatment label (as a
        string): ``treatment_totals`` :math:`y_{i.}`, ``adjusted_treatment_totals`` :math:`Q_i`,
        ``intrablock_effects`` :math:`\hat\tau_i`, ``totals_of_blocks_with`` :math:`\sum_j n_{ij}
        y_{.j}`, ``interblock_effects`` :math:`\tilde\tau_i` and ``combined_effects``
        :math:`\tau_i^*`; by block label: ``block_totals`` :math:`y_{.j}` and
        ``adjusted_block_totals`` :math:`Q'_j = y_{.j} - \tfrac{1}{r}\sum_i n_{ij}\,y_{i.}`;
        ``sums_of_squares`` (``total``, ``treatments_unadjusted``, ``treatments_adjusted``,
        ``blocks_unadjusted``, ``blocks_adjusted``, ``error``), ``df_error``, ``ms_error`` and
        ``sigma2_blocks`` (:math:`\hat\sigma_\beta^2`).

    Raises
    ------
    ValueError
        If a column is missing, a treatment or block label is missing, a response is not a finite
        number, a treatment appears twice in a block, or the design is not a balanced incomplete block
        design: blocks of different sizes, a block holding every treatment, treatments run a different
        number of times, or pairs of treatments sharing different numbers of blocks.
    """
    y, incidence, treatments, blocks = _layout(data, treatment, block, response)
    a, b = incidence.shape
    k, r, lam = _balance(incidence, treatments)
    n = int(incidence.sum())
    treatment_totals, block_totals = y.sum(axis=1), y.sum(axis=0)
    grand = float(block_totals.sum())
    with_blocks = incidence @ block_totals  # sum over j of n_ij y_.j
    adjusted = treatment_totals - with_blocks / k
    adjusted_blocks = block_totals - incidence.T @ treatment_totals / r

    observed = y[incidence == 1]
    total = float(observed @ observed - grand**2 / n)
    treatments_adjusted = float(k * adjusted @ adjusted / (lam * a))
    treatments_unadjusted = float(treatment_totals @ treatment_totals / r - grand**2 / n)
    blocks_unadjusted = float(block_totals @ block_totals / k - grand**2 / n)
    error = total - treatments_adjusted - blocks_unadjusted
    blocks_adjusted = treatments_adjusted + blocks_unadjusted - treatments_unadjusted
    df_error = n - a - b + 1
    ms_error = error / df_error
    sigma2_blocks = max(0.0, (blocks_adjusted / (b - 1) - ms_error) * (b - 1) / (a * (r - 1)))

    between = with_blocks - k * r * grand / n
    within_weight = ms_error + k * sigma2_blocks
    combined = (k * adjusted * within_weight + between * ms_error) / ((r - lam) * ms_error + lam * a * within_weight)

    def by_treatment(values: np.ndarray) -> dict[str, float]:
        return dict(zip(treatments, values.tolist(), strict=True))

    return {
        "n_treatments": a,
        "n_blocks": b,
        "block_size": k,
        "replicates": r,
        "concurrences": lam,
        "n_runs": n,
        "treatment_totals": by_treatment(treatment_totals),
        "adjusted_treatment_totals": by_treatment(adjusted),
        "intrablock_effects": by_treatment(k * adjusted / (lam * a)),
        "totals_of_blocks_with": by_treatment(with_blocks),
        "interblock_effects": by_treatment(between / (r - lam)),
        "combined_effects": by_treatment(combined),
        "block_totals": dict(zip(blocks, block_totals.tolist(), strict=True)),
        "adjusted_block_totals": dict(zip(blocks, adjusted_blocks.tolist(), strict=True)),
        "sums_of_squares": {
            "total": total,
            "treatments_unadjusted": treatments_unadjusted,
            "treatments_adjusted": treatments_adjusted,
            "blocks_unadjusted": blocks_unadjusted,
            "blocks_adjusted": blocks_adjusted,
            "error": error,
        },
        "df_error": df_error,
        "ms_error": ms_error,
        "sigma2_blocks": sigma2_blocks,
    }


def _levels(column: pd.Series) -> list[str]:
    """Return a column's labels as strings, in natural order: by length, then by value."""
    return sorted(column.astype(str).unique(), key=lambda label: (len(label), label))


def _layout(
    data: pd.DataFrame, treatment: str, block: str, response: str
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Return the responses as a treatment-by-block table (0 where not run), the incidence, and the labels."""
    missing = [name for name in (treatment, block, response) if name not in data.columns]
    if missing:
        msg = f"data has no column {missing}; its columns are {list(data.columns)}."
        raise ValueError(msg)
    for name in (treatment, block):
        unlabeled = data[name].isna().to_numpy()
        if unlabeled.any():
            msg = f"Column {name!r} has no label for the runs {data.index[unlabeled].tolist()}; every run needs one."
            raise ValueError(msg)
    values = pd.to_numeric(data[response], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        msg = f"Each value of {response!r} must be a finite number."
        raise ValueError(msg)
    treatments, blocks = _levels(data[treatment]), _levels(data[block])
    rows = data[treatment].astype(str).map({label: i for i, label in enumerate(treatments)}).to_numpy()
    columns = data[block].astype(str).map({label: j for j, label in enumerate(blocks)}).to_numpy()
    incidence = np.zeros((len(treatments), len(blocks)))
    np.add.at(incidence, (rows, columns), 1)
    if incidence.max() > 1:
        msg = "A treatment appears more than once in a block; a balanced incomplete block design runs it once."
        raise ValueError(msg)
    y = np.zeros_like(incidence)
    y[rows, columns] = values
    return y, incidence, treatments, blocks


def _balance(incidence: np.ndarray, treatments: list[str]) -> tuple[int, int, int]:
    """Return k, r and lambda, refusing a layout that is not a balanced incomplete block design."""
    a = incidence.shape[0]
    sizes, replicates = incidence.sum(axis=0), incidence.sum(axis=1)
    if len(set(sizes)) != 1 or sizes[0] >= a or len(set(replicates)) != 1:
        msg = (
            "This is not a balanced incomplete block design: the blocks must hold the same number of "
            f"treatments, fewer than all {a}, and each treatment must be run equally often; the block "
            f"sizes are {sorted(set(sizes.astype(int).tolist()))} and the replicates "
            f"{sorted(set(replicates.astype(int).tolist()))}."
        )
        raise ValueError(msg)
    concurrences = incidence @ incidence.T
    pairs = {(treatments[i], treatments[j]): int(concurrences[i, j]) for i, j in itertools.combinations(range(a), 2)}
    if len(set(pairs.values())) != 1:
        msg = (
            "This is not a balanced incomplete block design: pairs of treatments share different numbers of "
            f"blocks, {pairs}."
        )
        raise ValueError(msg)
    return int(sizes[0]), int(replicates[0]), next(iter(pairs.values()))


# --------------------------------------------------------------------------- construction
#: The largest design :func:`balanced_incomplete_block_design` builds, in blocks.
MAX_BLOCKS = 2000

#: The candidate base blocks one pass of a difference-family search tries before it gives up, and the passes. A
#: backtracking search spends most of its time deep in one hopeless branch, so many short passes, each trying the
#: candidates in a new order, find far more designs than one long pass of the same total length.
_SEARCH_BUDGET = 5_000
_SEARCH_PASSES = 20

#: The most base blocks a difference-family search looks for; a design needing more is left to the other constructions.
_MAX_BASE_BLOCKS = 20

_Blocks = list[tuple[int, ...]]

#: Base blocks that the bounded search misses, keyed by (v, k, lambda): the runs the treatments make, as
#: ``(m, cycles, fixed)`` of :class:`_Cycles`, and the base blocks. Those of (25, 4, 1) were found by a longer run of
#: the same search (budget 200,000, seed 19); those of (41, 5, 1) are the cyclic difference family given in #1644.
#: The design they develop into is checked before it is returned, as every design is.
_STORED_BASE_BLOCKS: dict[tuple[int, int, int], tuple[tuple[int, int, int], _Blocks]] = {
    (25, 4, 1): (
        (5, 5, 0),
        [
            (0, 1, 6, 11),
            (0, 2, 14, 21),
            (5, 6, 18, 20),
            (3, 5, 7, 23),
            (8, 10, 11, 20),
            (6, 10, 12, 16),
            (0, 13, 15, 16),
            (3, 6, 15, 17),
            (3, 16, 20, 21),
            (14, 19, 20, 22),
        ],
    ),
    (41, 5, 1): ((41, 1, 0), [(0, 1, 4, 11, 29), (0, 2, 8, 17, 22)]),
}


def balanced_incomplete_block_design(
    n_treatments: int,
    block_size: int,
    n_blocks: int | None = None,
    balanced_positions: bool = False,
    random_state: int | np.random.Generator | None = None,
) -> dict[str, Any]:
    r"""Construct a balanced incomplete block design, randomized, for :func:`bibd_analysis`.

    A BIBD puts :math:`a` treatments in :math:`b` blocks of :math:`k`, each treatment :math:`r`
    times and each pair of treatments together in :math:`\lambda` blocks. It needs
    :math:`bk = ar` and :math:`\lambda(a - 1) = r(k - 1)`, and :math:`b \ge a` (Fisher's
    inequality); these are checked first. Two theorems then rule out some designs that meet them: a
    symmetric design (:math:`b = a`) must pass the Bruck-Ryser-Chowla test, and a design with
    :math:`r = k + \lambda` and :math:`\lambda \le 2` is the residual of a symmetric design that
    must pass it (Hall and Connor), which rules out 15 treatments in 21 blocks of 5. Some sizes that
    pass both are known from exhaustive computer searches not to exist, and are refused with their
    source: with each pair together once, 111 treatments in blocks of 11 (the projective plane of
    order 10), 100 in blocks of 10 (its residual) and 46 in blocks of 6; and 22 treatments in 33
    blocks of 8, each pair together 4 times. A design and its complement exist together, so the
    complement is tested as well. The blocks come from the
    first construction that gives the design (Cochran and Cox, 1957, chapter 11):

    - every :math:`k`-subset of the treatments, when :math:`\lambda = \binom{a-2}{k-2}`;
    - the complement of each block of a design in blocks of :math:`a - k`, when :math:`k > a/2`;
    - the lines of the affine plane over the field of :math:`q` elements (:math:`a = q^2`,
      :math:`k = q`, :math:`\lambda = 1`), or of the projective plane (:math:`a = q^2 + q + 1`,
      :math:`k = q + 1`, :math:`\lambda = 1`);
    - a difference family found by search: base blocks developed modulo :math:`m`, the
      treatments one cycle of :math:`m` (a cyclic design) or several (Bose's method of mixed
      differences), with or without a fixed point. No two base blocks are translates of each
      other, so no block repeats. The search is bounded; for 25 treatments in blocks of 4 and 41
      in blocks of 5, each pair once, base blocks are stored;
    - when :math:`r = k + \lambda`, a symmetric design of :math:`a + r` treatments in blocks of
      :math:`r` built as above, less one block and its treatments (a residual design);
    - a design of a smaller :math:`\lambda` repeated, the fewest times that give the design.

    Every design is checked before it is returned: each treatment in :math:`r` blocks, each pair in
    :math:`\lambda`. The search is bounded, so the default is the smallest design these
    constructions give, which is not always the smallest that exists.

    Parameters
    ----------
    n_treatments : int
        The number of treatments, :math:`a`, at least 3.
    block_size : int
        The runs in each block, :math:`k`, from 2 to :math:`a - 1`.
    n_blocks : int, optional
        The number of blocks, :math:`b`. By default, the fewest for which a design is built.
    balanced_positions : bool, default False
        Order the runs within each block so that each treatment is equally often in each of the
        :math:`k` positions, a second blocking factor such as the time of day or the place on a
        machine: a Youden square when :math:`b = a`, each treatment once in each position. It needs
        :math:`b` to be a multiple of :math:`a`. Any BIBD can be so ordered, as the blocks and the
        treatments make a regular bipartite graph whose edges split into :math:`k` perfect matchings
        (Konig), one per position.
    random_state : int, numpy.random.Generator or None
        Seed or generator for the randomization: the treatments' labels, the order of the blocks
        and the order of the runs within each block (with ``balanced_positions``, the order of the
        positions instead).

    Returns
    -------
    dict[str, Any]
        ``runs``, a DataFrame with ``RunOrder``, ``block``, ``position`` (with
        ``balanced_positions`` only) and ``treatment``, all numbered from 1, the blocks in turn;
        ``n_treatments``, ``n_blocks``, ``block_size``, ``replicates``
        (:math:`r`), ``concurrences`` (:math:`\lambda`) and ``n_runs``, named as
        :func:`bibd_analysis` names them; and ``construction``, how the blocks were made.

    Raises
    ------
    ValueError
        If the sizes are not whole numbers in range, ``n_blocks`` breaks one of the necessary
        conditions or a theorem rules the design out (the message says which and why), no
        construction here gives it, or the smallest design built would have more than
        :data:`MAX_BLOCKS` blocks.

    References
    ----------
    Bose, R. C. (1939), On the construction of balanced incomplete block designs, *Annals of
    Eugenics* 9, 353-399.
    Bilous, R. T., Lam, C. W. H., Thiel, L. H., Li, P. C., van Rees, G. H. J., Radziszowski, S. P.,
    Holzmann, W. H. and Kharaghani, H. (2007), There is no 2-(22, 8, 4) block design, *Journal of
    Combinatorial Designs* 15, 262-267.
    Bruck, R. H. and Ryser, H. J. (1949), The nonexistence of certain finite projective planes,
    *Canadian Journal of Mathematics* 1, 88-93.
    Chowla, S. and Ryser, H. J. (1950), Combinatorial problems, *Canadian Journal of Mathematics*
    2, 93-99.
    Cochran, W. G. and Cox, G. M. (1957), *Experimental Designs*, 2nd edition, Wiley, chapter 11.
    Hall, M. and Connor, W. S. (1954), An embedding theorem for balanced incomplete block designs,
    *Canadian Journal of Mathematics* 6, 35-41.
    Houghten, S. K., Thiel, L. H., Janssen, J. and Lam, C. W. H. (2001), There is no (46, 6, 1)
    block design, *Journal of Combinatorial Designs* 9, 60-71.
    Lam, C. W. H., Thiel, L. and Swiercz, S. (1989), The non-existence of finite projective planes
    of order 10, *Canadian Journal of Mathematics* 41, 1117-1123.
    Serre, J.-P. (1973), *A Course in Arithmetic*, Springer, chapter III (the Hilbert symbol).

    Examples
    --------
    Seven treatments in blocks of three: the Fano plane, each pair of treatments together once.

    >>> design = balanced_incomplete_block_design(7, 3, random_state=1)
    >>> design["n_blocks"], design["replicates"], design["concurrences"], design["construction"]
    (7, 3, 1, 'the lines of the projective plane over the field of 2 elements')
    """
    a, k, n_blocks = _check_sizes(n_treatments, block_size, n_blocks)
    if n_blocks is not None:
        lambdas = [_concurrences(a, k, n_blocks)]
        if balanced_positions and n_blocks % a:
            raise ValueError(
                f"balanced_positions needs the number of blocks to be a multiple of the {a} treatments, so each fills "
                f"each position equally often; {n_blocks} is not."
            )
    else:  # with balanced positions, only the designs whose r is a multiple of k: b = a r / k blocks
        lambdas = [
            c for c in _feasible_concurrences(a, k) if not balanced_positions or c * (a - 1) % (k * (k - 1)) == 0
        ]
    for concurrences in lambdas:
        found = _construct(a, k, concurrences)
        if found is not None:
            break
    else:
        smallest = "" if n_blocks is None else _smallest(a, k)
        raise ValueError(
            f"No construction here gives {a} treatments in blocks of {k}"
            + (f" in {n_blocks} blocks" if n_blocks is not None else f" in at most {MAX_BLOCKS} blocks")
            + (", each treatment equally often in each position" if balanced_positions and n_blocks is None else "")
            + f"; the necessary conditions hold, so the design may still exist.{smallest}"
        )
    blocks, construction = found
    if balanced_positions:
        blocks = _in_positions(blocks)
        times = len(blocks) // a
        construction += (
            ", as a Youden square: each treatment once in each position"
            if times == 1
            else f", each treatment {times} times in each position"
        )
    runs = _randomized(blocks, a, check_random_state(random_state), balanced_positions)
    return {
        "runs": runs,
        "n_treatments": a,
        "n_blocks": len(blocks),
        "block_size": k,
        "replicates": len(blocks) * k // a,
        "concurrences": concurrences,
        "n_runs": len(runs),
        "construction": construction,
    }


def _check_sizes(a: int, k: int, b: int | None) -> tuple[int, int, int | None]:
    """Return the sizes as ints, refusing sizes that are not whole numbers in range."""
    for name, value in (("n_treatments", a), ("block_size", k), ("n_blocks", b)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, numbers.Integral)):
            raise ValueError(f"{name} must be a whole number, not {value!r}.")
    a, k = int(a), int(k)
    if a < 3:
        raise ValueError(f"A balanced incomplete block design needs at least 3 treatments, not {a}.")
    if not 2 <= k < a:
        raise ValueError(
            f"block_size must be from 2 to {a - 1}, not {k}: a block of all {a} treatments is a randomized complete "
            "block, and a block of one compares nothing."
        )
    return a, k, None if b is None else int(b)


def _concurrences(a: int, k: int, b: int) -> int:
    """Return lambda for ``b`` blocks, saying which necessary condition fails if one does."""
    if b * k % a:
        raise ValueError(f"b k = a r has no whole r: {b} blocks of {k} are {b * k} runs, not a multiple of {a}.")
    r = b * k // a
    if r * (k - 1) % (a - 1):
        raise ValueError(
            f"lambda (a - 1) = r (k - 1) has no whole lambda: each treatment in r = {r} blocks meets "
            f"r (k - 1) = {r * (k - 1)} others, not a multiple of a - 1 = {a - 1}."
        )
    if b < a:
        raise ValueError(f"Fisher's inequality b >= a fails: {b} blocks for {a} treatments.")
    concurrences = r * (k - 1) // (a - 1)
    reason = _ruled_out(a, k, b, concurrences)
    if reason is not None:
        raise ValueError(f"No such design exists: {reason}.")
    return concurrences


def _ruled_out(a: int, k: int, b: int, concurrences: int) -> str | None:
    """Say why no design of these sizes exists, or None if neither theorem below rules it out.

    A symmetric design (b = a) must pass the Bruck-Ryser-Chowla test. A design with r = k + lambda
    and lambda at most 2 is the residual of a symmetric design of a + r treatments in blocks of r
    (Hall and Connor, 1954), so that design must pass it. The complement of a design is a design,
    so the complement must pass both as well.
    """
    reason = _not_residual(a, k, b, concurrences)
    if reason is None and a - k >= 2:  # blocks of all treatments but one have no complement design
        complement = _not_residual(a, a - k, b, b - 2 * (b * k // a) + concurrences)
        reason = complement and f"its complement, in blocks of {a - k}, would be a design, and {complement}"
    return reason


#: Sizes that pass the Bruck-Ryser-Chowla and Hall-Connor tests and that an exhaustive computer search has
#: shown not to exist, keyed by (treatments, block size, lambda). Not a complete list: these are the ones known
#: here. ``_not_residual`` reads it for a residual's symmetric design, and ``_ruled_out`` for a complement.
_KNOWN_ABSENT: dict[tuple[int, int, int], str] = {
    (111, 11, 1): (
        "a projective plane of order 10, 111 treatments in blocks of 11 with each pair together once, does not "
        "exist (Lam, Thiel and Swiercz, 1989, by an exhaustive computer search)"
    ),
    (46, 6, 1): (
        "46 treatments in blocks of 6 with each pair together once do not make a design (Houghten, Thiel, "
        "Janssen and Lam, 2001, by an exhaustive computer search)"
    ),
    (22, 8, 4): (
        "22 treatments in 33 blocks of 8 with each pair together 4 times do not make a design (Bilous, Lam, Thiel, "
        "Li, van Rees, Radziszowski, Holzmann and Kharaghani, 2007, by an exhaustive computer search)"
    ),
}


def _not_residual(a: int, k: int, b: int, concurrences: int) -> str | None:
    """Return why this design cannot exist, from the table of sizes known not to, or why the symmetric design
    that it is, or is the residual of, cannot exist; None if it may.
    """
    if (a, k, concurrences) in _KNOWN_ABSENT:
        return _KNOWN_ABSENT[a, k, concurrences]
    r = b * k // a
    if b == a:
        return _symmetric_ruled_out(a, k, concurrences)
    if concurrences <= 2 and r == k + concurrences:  # Hall and Connor's theorem stops at lambda = 2
        reason = _not_residual(a + r, r, a + r, concurrences)
        return reason and (
            f"r = k + lambda with lambda <= 2 makes it the residual of a symmetric design of {a + r} treatments in "
            f"blocks of {r} (Hall and Connor), and {reason}"
        )
    return None


def _symmetric_ruled_out(v: int, k: int, concurrences: int) -> str | None:
    """Return why the Bruck-Ryser-Chowla theorem rules out a symmetric (v, k, lambda) design, or None if it does not.

    For an even v, k - lambda must be a square. For an odd v, x^2 = (k - lambda) y^2 + (-1)^((v-1)/2) lambda z^2
    must have a solution in integers not all zero, which by Hasse's principle holds when the Hilbert symbol of the two
    coefficients is 1 at every prime.
    """
    n = k - concurrences
    if v % 2 == 0:
        if math.isqrt(n) ** 2 == n:
            return None
        return (
            f"a symmetric design of an even number of treatments needs k - lambda = {n} to be a square "
            "(Bruck, Ryser and Chowla)"
        )
    c = concurrences if v % 4 == 1 else -concurrences
    if all(_hilbert_symbol(n, c, p) == 1 for p in _prime_factors(2 * n * abs(c))):
        return None
    return (
        f"a symmetric design of an odd number of treatments needs x^2 = {n}y^2 {'+' if c > 0 else '-'} "
        f"{'' if abs(c) == 1 else abs(c)}z^2 "
        "to have a solution in integers not all zero, and it has none (Bruck, Ryser and Chowla)"
    )


def _prime_factors(n: int) -> list[int]:
    """Return the distinct prime factors of the positive integer ``n``, smallest first."""
    primes, p = [], 2
    while p * p <= n:
        if n % p == 0:
            primes.append(p)
            while n % p == 0:
                n //= p
        p += 1
    return [*primes, n] if n > 1 else primes


def _hilbert_symbol(a: int, b: int, p: int) -> int:
    """Return the Hilbert symbol of the non-zero integers a and b at the prime p (Serre, 1973, chapter III, 1.2)."""
    alpha, beta = 0, 0
    while a % p == 0:
        a, alpha = a // p, alpha + 1
    while b % p == 0:
        b, beta = b // p, beta + 1
    if p == 2:  # the prime 2 has its own formula
        exponent = (a - 1) // 2 * ((b - 1) // 2) + alpha * ((b * b - 1) // 8) + beta * ((a * a - 1) // 8)
        return -1 if exponent % 2 else 1
    exponent = alpha * beta * (p - 1) // 2
    exponent += beta * (pow(a % p, (p - 1) // 2, p) != 1) + alpha * (pow(b % p, (p - 1) // 2, p) != 1)
    return -1 if exponent % 2 else 1


def _feasible_concurrences(a: int, k: int) -> list[int]:
    """Return every lambda the necessary conditions allow, smallest first, up to :data:`MAX_BLOCKS` blocks."""
    found = []
    for concurrences in range(1, MAX_BLOCKS * k * (k - 1) // (a * (a - 1)) + 1):  # b = lambda a (a - 1) / (k (k - 1))
        r, rest = divmod(concurrences * (a - 1), k - 1)
        b, extra = divmod(a * r, k)
        if rest or extra or b < a:
            continue
        if _ruled_out(a, k, b, concurrences) is None:
            found.append(concurrences)
    return found


def _smallest(a: int, k: int) -> str:
    """Name the smallest design built for ``a`` treatments in blocks of ``k``, for a refusal."""
    for concurrences in _feasible_concurrences(a, k):
        found = _construct(a, k, concurrences)
        if found is not None:
            return f" The smallest built has {len(found[0])} blocks (lambda = {concurrences})."
    return ""


@functools.cache
def _construct(v: int, k: int, concurrences: int) -> tuple[_Blocks, str] | None:
    """Return the blocks of a BIBD and how they were made, checked; None if no construction here gives it."""
    found = _build(v, k, concurrences)
    return found if found is not None and _is_bibd(found[0], v, k, concurrences) else None


def _build(v: int, k: int, concurrences: int) -> tuple[_Blocks, str] | None:
    """Return the blocks from the first construction that applies, unchecked."""
    b = concurrences * v * (v - 1) // (k * (k - 1))
    if concurrences == math.comb(v - 2, k - 2):
        return list(itertools.combinations(range(v), k)), f"every {k}-subset of the {v} treatments"
    if 2 * k > v and v - k >= 2:  # the planes have k <= v/2, and the complements of a difference family are one
        found = _construct(v, v - k, b - 2 * (b * k // v) + concurrences)
        if found is not None:
            return [tuple(sorted(set(range(v)) - set(block))) for block in found[0]], f"the complements of {found[1]}"
    else:
        for attempt in (_affine_plane, _projective_plane, _stored, _difference_family, _residual):
            blocks = attempt(v, k, concurrences)
            if blocks is not None:
                return blocks
    for times in range(2, concurrences + 1):  # the fewest repeats of a design with no block repeated in it
        if concurrences % times == 0 and (concurrences // times) in _feasible_concurrences(v, k):
            found = _construct(v, k, concurrences // times)
            if found is not None and len(set(found[0])) == len(found[0]):
                return found[0] * times, f"{found[1]}, {times} times"
    return None


def _affine_plane(v: int, k: int, concurrences: int) -> tuple[_Blocks, str] | None:
    """Return the lines of the affine plane over GF(k) when ``v = k**2`` and lambda is 1."""
    if concurrences != 1 or v != k * k or prime_power(k) is None:
        return None
    multiply, subtract = _field_tables(k)
    add = subtract[:, subtract[0]]  # x + y = x - (0 - y)
    lines = [tuple(sorted(x * k + int(add[multiply[m, x], c]) for x in range(k))) for m in range(k) for c in range(k)]
    lines += [tuple(c * k + y for y in range(k)) for c in range(k)]
    return lines, f"the lines of the affine plane over the field of {k} elements"


def _projective_plane(v: int, k: int, concurrences: int) -> tuple[_Blocks, str] | None:
    """Return the lines of the projective plane over GF(k - 1) when ``v = q**2 + q + 1`` and lambda is 1."""
    q = k - 1
    if concurrences != 1 or v != q * q + q + 1 or prime_power(q) is None:
        return None
    multiply, subtract = _field_tables(q)
    add = subtract[:, subtract[0]]
    points = [(1, y, z) for y in range(q) for z in range(q)] + [(0, 1, z) for z in range(q)] + [(0, 0, 1)]

    def meets(line: tuple[int, int, int], point: tuple[int, int, int]) -> bool:
        products = [int(multiply[u, w]) for u, w in zip(line, point, strict=True)]
        return int(add[add[products[0], products[1]], products[2]]) == 0

    lines = [tuple(i for i, point in enumerate(points) if meets(line, point)) for line in points]
    return lines, f"the lines of the projective plane over the field of {q} elements"


def _stored(v: int, k: int, concurrences: int) -> tuple[_Blocks, str] | None:
    """Return the design the stored base blocks develop into, if there are any for it."""
    if (v, k, concurrences) not in _STORED_BASE_BLOCKS:
        return None
    runs, base = _STORED_BASE_BLOCKS[v, k, concurrences]
    return _developed(base, _Cycles(*runs))


def _residual(v: int, k: int, concurrences: int) -> tuple[_Blocks, str] | None:
    """Return a symmetric design of v + r treatments in blocks of r, less a block and its treatments, if r = k + lambda.

    Any two blocks of a symmetric design share lambda treatments, so each block left keeps r - lambda = k of them.
    """
    r = concurrences * (v - 1) // (k - 1)
    found = _construct(v + r, r, concurrences) if r == k + concurrences else None
    if found is None:
        return None
    removed = set(found[0][0])
    label = {t: i for i, t in enumerate(t for t in range(v + r) if t not in removed)}
    blocks = [tuple(sorted(label[t] for t in block if t not in removed)) for block in found[0][1:]]
    return blocks, f"{found[1]}, less one block and its treatments (a residual design)"


def _difference_family(v: int, k: int, concurrences: int) -> tuple[_Blocks, str] | None:
    """Search for base blocks whose development modulo m is the design.

    The treatments are ``cycles`` runs of m (treatment ``i m + x`` is x in run i), with or without
    a fixed point labelled ``v - 1``. One run is a cyclic design, one run and the fixed point a
    1-rotational design, more runs Bose's (1939) method of mixed differences; fewer runs are tried
    first. Every base block is developed in full, m blocks each.
    """
    b = concurrences * v * (v - 1) // (k * (k - 1))
    for cycles in range(1, v // 3 + 1):
        for fixed in (0, 1):
            m, rest = divmod(v - fixed, cycles)
            if rest or m < 3 or b % m or b // m > _MAX_BASE_BLOCKS:  # a run of 1 or 2 treatments develops into little
                continue
            layout = _Cycles(m, cycles, fixed)
            base = _base_blocks(layout, k, concurrences, b // m)
            if base is not None:
                return _developed(base, layout)
    return None


class _Cycles:
    """The treatments as runs of m residues and a fixed point or none, and the pairs a base block's development covers.

    An ordered pair of treatments in a base block falls in one cell, and its development holds every pair of that cell
    once: a difference ``y - x`` within run i (both orders count, as both differences arise), a difference from run i to
    a later run j, or the fixed point with run j. A design needs every cell covered lambda times.
    """

    def __init__(self, m: int, cycles: int, fixed: int) -> None:
        self.m, self.cycles, self.v = m, cycles, m * cycles + fixed
        mixed = {(i, j): n for n, (i, j) in enumerate(itertools.combinations(range(cycles), 2))}
        self.n_cells = m * cycles + m * len(mixed) + cycles * fixed
        self.cell = [[self._cell(p, q, mixed) for q in range(self.v)] for p in range(self.v)]
        self.pair: dict[int, tuple[int, int]] = {}  # each cell's pair with its first treatment at residue 0
        for p in [i * m for i in range(cycles)] + [m * cycles] * fixed:
            for q in range(self.v):
                if self.cell[p][q] >= 0:
                    self.pair.setdefault(self.cell[p][q], (p, q))

    def _cell(self, p: int, q: int, mixed: dict[tuple[int, int], int]) -> int:
        m, infinity = self.m, self.m * self.cycles
        if q in (p, infinity):
            return -1
        if p == infinity:
            return m * self.cycles + m * len(mixed) + q // m
        (i, x), (j, y) = divmod(p, m), divmod(q, m)
        if i == j:
            return i * m + (y - x) % m
        return m * self.cycles + mixed[i, j] * m + (y - x) % m if i < j else -1

    def shifted(self, t: int, shift: int) -> int:
        """Return treatment ``t`` moved ``shift`` places along its run; the fixed point stays."""
        return t if t == self.m * self.cycles else t - t % self.m + (t + shift) % self.m

    def orbit(self, block: tuple[int, ...]) -> tuple[int, ...] | None:
        """Return the first of the block's translates, or None when fewer than m of them differ (a repeated block)."""
        translates = {tuple(sorted(self.shifted(t, shift) for t in block)) for shift in range(self.m)}
        return min(translates) if len(translates) == self.m else None

    def cells(self, need: list[int], block: tuple[int, ...]) -> list[int] | None:
        """Return the cells the block covers, or None as soon as one would be covered more than ``need`` allows."""
        covered: dict[int, int] = {}
        for p in block:
            for q in block:
                if (c := self.cell[p][q]) >= 0:
                    covered[c] = covered.get(c, 0) + 1
                    if covered[c] > need[c]:
                        return None
        return [c for c, times in covered.items() for _ in range(times)]

    def target(self, concurrences: int) -> list[int]:
        """Return the cover each cell needs: lambda, but none for the zero difference within a run."""
        need = [concurrences] * self.n_cells
        for i in range(self.cycles):
            need[i * self.m] = 0
        return need


def _base_blocks(layout: _Cycles, k: int, concurrences: int, n_base: int) -> _Blocks | None:
    """Return ``n_base`` base blocks whose development is the design, or None if the search passes find none.

    The first pass tries the candidates in order, the others in an order shuffled by a generator
    of fixed seed, so the design found does not depend on the caller's ``random_state``.
    """
    # Fixed sample: the orders the candidates are searched in; the caller's random_state randomizes the design found.
    order = np.random.default_rng(0)
    for attempt in range(_SEARCH_PASSES):
        found = _search(layout, k, concurrences, n_base, order if attempt else None)
        if found is not None:
            return found
    return None


def _search(
    layout: _Cycles, k: int, concurrences: int, n_base: int, order: np.random.Generator | None
) -> _Blocks | None:
    """Backtrack over base blocks, each one covering the first cell still short of ``concurrences``.

    In any solution some base block holds a pair of that cell, and its translate holds the pair
    with the first treatment at residue 0, so trying only such blocks loses no solution and
    prunes the search hard.
    """
    need, chosen, budget = layout.target(concurrences), [], [_SEARCH_BUDGET]
    orbits: set[tuple[int, ...]] = set()  # no two base blocks translates of each other, so no block repeats

    def extend(first: int, left: int) -> bool:
        first = next((c for c in range(first, layout.n_cells) if need[c] > 0), layout.n_cells)
        if first == layout.n_cells or left == 0:
            return first == layout.n_cells and left == 0
        pair = layout.pair[first]
        others = [t for t in range(layout.v) if t not in pair]
        if order is not None:
            order.shuffle(others)
        for rest in itertools.combinations(others, k - 2):
            budget[0] -= 1
            if budget[0] < 0:
                return False
            block = tuple(sorted((*pair, *rest)))
            covered = layout.cells(need, block)
            orbit = None if covered is None else layout.orbit(block)
            if covered is None or orbit is None or orbit in orbits:
                continue
            for c in covered:
                need[c] -= 1
            chosen.append(block)
            orbits.add(orbit)
            if extend(first, left - 1):
                return True
            chosen.pop()
            orbits.discard(orbit)
            for c in covered:
                need[c] += 1
        return False

    return chosen if extend(0, n_base) else None


def _developed(base: _Blocks, layout: _Cycles) -> tuple[_Blocks, str]:
    """Return the blocks of the base blocks developed modulo m, and how they were made."""
    m, cycles, infinity = layout.m, layout.cycles, layout.m * layout.cycles
    blocks = [tuple(sorted(layout.shifted(t, shift) for t in block)) for block in base for shift in range(m)]
    shown = ", ".join(str(tuple("inf" if t == infinity else t for t in block)) for block in base)
    what = "base block" if len(base) == 1 else "base blocks"
    how = f"the {what} {shown} developed modulo {m}"
    if cycles > 1:
        runs = ", ".join(f"{i * m}-{i * m + m - 1}" for i in range(cycles))
        how += f" within each of the runs {runs} (Bose's mixed differences)"
    return blocks, how + (" with a fixed point" if layout.v > infinity else "")


def _is_bibd(blocks: _Blocks, v: int, k: int, concurrences: int) -> bool:
    """Say whether the blocks are a BIBD: each of size k, each pair of treatments together ``concurrences`` times."""
    incidence = np.zeros((v, len(blocks)), dtype=int)
    for j, block in enumerate(blocks):
        incidence[list(block), j] = 1
    if not all(len(set(block)) == k for block in blocks):
        return False
    pairs = incidence @ incidence.T
    off = pairs[~np.eye(v, dtype=bool)]
    return bool(np.all(off == concurrences) and len(set(np.diag(pairs))) == 1)


def _in_positions(blocks: _Blocks) -> _Blocks:
    """Order each block's treatments so that each treatment is as equally often in each position as its runs allow.

    Each treatment's appearances are split into groups of at most k, one node of a bipartite graph per
    group, so every block has k edges and every group at most k. A bipartite graph of largest degree k
    splits into k matchings (Konig, 1916), and each of them covers every node of degree k. So a matching
    that covers the blocks and the full groups exists; taking it out leaves the largest degree k - 1, so
    the next one exists. The j-th matching gives each block its treatment in position j. A treatment run r
    times is then in each position floor(r / k) or ceil(r / k) times: r / k times each when k divides r.
    """
    k = len(blocks[0])
    groups: list[int] = []  # the treatment of each group
    count: dict[int, int] = {}  # each treatment's appearances so far
    group_of: dict[int, int] = {}  # each treatment's group being filled
    pairs: list[tuple[int, int]] = []  # block and group of each appearance
    for i, block in enumerate(blocks):
        for t in block:
            if count.get(t, 0) % k == 0:
                group_of[t] = len(groups)
                groups.append(t)
            pairs.append((i, group_of[t]))
            count[t] = count.get(t, 0) + 1
    edges = np.zeros((len(blocks), len(groups)), dtype=int)  # block by group; at least as many groups as blocks
    edges[tuple(zip(*pairs, strict=True))] = 1
    ordered: list[list[int]] = [[] for _ in blocks]
    for degree in range(k, 0, -1):  # the largest degree left
        full = edges.sum(axis=0) == degree
        rows, columns = linear_sum_assignment(edges * (1 + full), maximize=True)  # most edges, then most full groups
        for i, j in zip(rows, columns, strict=True):
            ordered[i].append(groups[j])
        edges[rows, columns] = 0
    return [tuple(block) for block in ordered]


def _randomized(blocks: _Blocks, v: int, rng: np.random.Generator, positions: bool) -> pd.DataFrame:
    """Return the runs with the treatments relabelled, the blocks reordered and the runs within each block shuffled.

    With ``positions`` the order within each block is kept and the positions are relabelled instead, which keeps
    each treatment's count in each position.
    """
    label = rng.permutation(v) + 1
    place = rng.permutation(len(blocks[0])) if positions else None  # position p is shown as place[p] + 1
    rows: list[tuple[int, ...]] = []
    for number, j in enumerate(rng.permutation(len(blocks)), start=1):
        if place is None:
            rows += [(number, int(label[t])) for t in rng.permutation(np.array(blocks[j]))]
        else:
            rows += [(number, int(place[p]) + 1, int(label[blocks[j][p]])) for p in np.argsort(place)]
    runs = pd.DataFrame(rows, columns=["block", "treatment"] if place is None else ["block", "position", "treatment"])
    runs.insert(0, "RunOrder", np.arange(1, len(runs) + 1))
    return runs
