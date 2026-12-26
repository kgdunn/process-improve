# (c) Kevin Dunn, 2010-2026. MIT License.
r"""MaxDiff (best-worst scaling): the sets to show, and the item scores from the choices.

A respondent sees several sets of a few items from a longer list, and in each set picks the best
item and the worst. It ranks many items where a rating scale separates them poorly (Finn and
Louviere, 1992). The sets are an incomplete block design with the items as its treatments: each
item is shown equally often, each pair of items together as evenly as the sizes allow, and each
item equally often in each position of a set.

:func:`maxdiff_design` makes the sets. The choices are read in two ways:

- :func:`maxdiff_counts`: how often an item was picked best, less how often worst, over the times
  it was shown, a number from -1 to 1;
- :func:`maxdiff_analysis`: the scores :math:`u_i` of the maximum-difference model (Marley and
  Louviere, 2005), in which a set :math:`S` gives the best item :math:`i` and the worst :math:`j`
  with probability

  .. math::

      P(i, j \mid S) = \frac{\exp(u_i - u_j)}{\sum_{p \ne q \in S} \exp(u_p - u_q)},

  fitted by maximum likelihood with :math:`\sum_i u_i = 0`. Twice the difference of two scores,
  :math:`2(u_i - u_j)`, is the log of the odds that :math:`i` is best and :math:`j` worst, to the
  reverse, as both picks turn on the difference.

References
----------
Eccleston, J. A. and Hedayat, A. (1974), On the theory of connected designs: characterization and
optimality, *Annals of Statistics* 2, 1238-1255.
Finn, A. and Louviere, J. J. (1992), Determining the appropriate response to evidence of public
concern: the case of food safety, *Journal of Public Policy and Marketing* 11(2), 12-25.
John, J. A. and Mitchell, T. J. (1977), Optimal incomplete block designs, *Journal of the Royal
Statistical Society B* 39, 39-43.
Louviere, J. J., Flynn, T. N. and Marley, A. A. J. (2015), *Best-Worst Scaling: Theory, Methods
and Applications*, Cambridge University Press.
Marley, A. A. J. and Louviere, J. J. (2005), Some probabilistic models of best, worst, and
best-worst choices, *Journal of Mathematical Psychology* 49, 464-480.
"""

from __future__ import annotations

import itertools
import math
import numbers
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse.csgraph import connected_components

from process_improve._random import check_random_state
from process_improve.experiments.incomplete_blocks import _construct, _in_positions, _randomized, _ruled_out
from process_improve.sensory._conditional_logit import NoFiniteEstimateError, fit_conditional_logit
from process_improve.univariate.metrics import _check_probability

#: Random starts of the search for a nearly balanced design; it stops at the first that is as even as any could be.
_STARTS = 20

_Sets = list[list[int]]


# --------------------------------------------------------------------------- the design
def maxdiff_design(
    n_items: int,
    n_sets: int,
    items_per_set: int,
    n_versions: int = 1,
    random_state: int | np.random.Generator | None = None,
) -> dict[str, Any]:
    r"""Make the sets of a MaxDiff study: which items each set shows, and in which position.

    The sets are a balanced incomplete block design when
    :func:`~process_improve.experiments.incomplete_blocks.balanced_incomplete_block_design` builds
    one of these sizes: every pair of items is then together equally often. Otherwise each item is
    shown :math:`\lfloor bk/v \rfloor` or :math:`\lceil bk/v \rceil` times (:math:`v` items in
    :math:`b` sets of :math:`k`) and a search makes the pairs as even as it can: it swaps items
    between sets while the sum of the squared pair counts falls, from several random starts. That
    sum is the (M,S) criterion of Eccleston and Hedayat (1974); a design whose pair counts differ
    by at most 1 is a regular graph design (John and Mitchell, 1977). The result says how even the
    design is, whichever way it was made.

    The items are connected: any two are joined by a chain of sets, each with an item in common with
    the next, over all versions together. Only then can :func:`maxdiff_analysis` compare every item
    with every other (Eccleston and Hedayat, 1974). A set of :math:`k` joins at most :math:`k - 1`
    items to the others, so this takes at least :math:`(v - 1) / (k - 1)` sets over all versions. If
    the design found leaves the items in groups, items are exchanged between sets to join them.

    In every design each item is as equally often in each position as its times shown allow: a
    count that differs by at most 1 between positions.

    Parameters
    ----------
    n_items : int
        The number of items, at least 3.
    n_sets : int
        The sets one respondent sees. Every item must be shown, so ``n_sets * items_per_set`` is at
        least ``n_items``, and the items must be connected, so ``n_versions * n_sets *
        (items_per_set - 1)`` is at least ``n_items - 1``; three or more showings of each item is usual.
    items_per_set : int
        The items in each set, from 2 to ``n_items - 1``. Four or five is usual.
    n_versions : int, default 1
        The versions of the questionnaire. Each is the same design with the items relabelled, the
        sets reordered and the positions relabelled at random, so every version is as even as the
        first, and over many versions each pair of items is together equally often on average.
    random_state : int, numpy.random.Generator or None
        Seed or generator for the search and the randomization.

    Returns
    -------
    dict[str, Any]
        ``sets``, a DataFrame with ``version``, ``set``, ``position`` and ``item``, all numbered
        from 1; ``concurrences``, the items-by-items table of the times each pair is together over
        all versions, with the times each item is shown on its diagonal; ``position_frequency``,
        the items-by-positions table of counts over all versions; ``balance``, one row per version
        and one for ``"all"`` versions, with the least and most times an item is shown
        (``shown_min``, ``shown_max``), a pair is together (``together_min``, ``together_max``) and
        an item is in a position (``position_min``, ``position_max``); ``n_items``, ``n_sets``,
        ``items_per_set`` and ``n_versions``; and ``construction``, how the sets were made.

    Raises
    ------
    TypeError
        If a size is not a whole number.
    ValueError
        If a size is out of range, or the sets cannot show every item or cannot connect them.

    Examples
    --------
    Seven items in seven sets of three: a balanced design, each pair of items together once.

    >>> design = maxdiff_design(7, 7, 3, random_state=1)
    >>> design["balance"].loc["all"].to_dict()
    {'shown_min': 3, 'shown_max': 3, 'together_min': 1, 'together_max': 1, 'position_min': 1, 'position_max': 1}

    Eight sets of three cannot be balanced; the search still makes every pair differ by at most 1.

    >>> design = maxdiff_design(7, 8, 3, random_state=1)
    >>> design["balance"].loc["all", ["shown_min", "shown_max", "together_min", "together_max"]].tolist()
    [3, 4, 1, 2]
    """
    v, b, k, versions = _check_sizes(n_items, n_sets, items_per_set, n_versions)
    rng = check_random_state(random_state)
    blocks, construction = _blocks(v, b, k, rng)
    frames = _versions(blocks, v, versions, rng)
    if _item_groups(frames, v).any():  # more groups than the one numbered 0
        blocks = _joined(blocks, v)
        construction = _evenness(blocks, v)
        frames = _versions(blocks, v, versions, rng)
        _join_versions(frames, v)
    sets = pd.concat(frames, ignore_index=True)
    together, positions = _counts_of(sets, v, k)
    rows: dict[int | str, dict[str, int]] = {
        version: _spread(*_counts_of(frame, v, k)) for version, frame in enumerate(frames, start=1)
    }
    rows["all"] = _spread(together, positions)
    items = pd.RangeIndex(1, v + 1, name="item")
    return {
        "sets": sets,
        "concurrences": pd.DataFrame(together, index=items, columns=items.rename(None)),
        "position_frequency": pd.DataFrame(positions, index=items, columns=pd.RangeIndex(1, k + 1, name="position")),
        "balance": pd.DataFrame.from_dict(rows, orient="index").rename_axis("version"),
        "n_items": v,
        "n_sets": b,
        "items_per_set": k,
        "n_versions": versions,
        "construction": construction,
    }


def _check_sizes(v: int, b: int, k: int, versions: int) -> tuple[int, int, int, int]:
    """Return the sizes as ints, refusing sizes that are not whole numbers in range."""
    for name, value in (("n_items", v), ("n_sets", b), ("items_per_set", k), ("n_versions", versions)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"{name} must be a whole number, not {value!r}.")
    v, b, k, versions = int(v), int(b), int(k), int(versions)
    if v < 3:
        raise ValueError(f"A MaxDiff study needs at least 3 items, not {v}.")
    if not 2 <= k < v:
        raise ValueError(f"items_per_set must be from 2 to {v - 1}, not {k}: a set shows some of the {v} items.")
    if versions < 1:
        raise ValueError(f"n_versions must be at least 1, not {versions}.")
    # a set joins at most k - 1 items to the others, and joining all the items takes v - 1
    least = max(math.ceil(v / k), math.ceil((v - 1) / (versions * (k - 1))))
    if b * k < v:
        raise ValueError(
            f"{b} sets of {k} show {b * k} items in all, fewer than the {v} items: n_sets must be at least "
            f"{least} to show every item and connect them."
        )
    if b < least:
        raise ValueError(
            f"{b} sets of {k} in {versions} version(s) leave the {v} items in groups never shown together, and "
            f"maxdiff_analysis could not compare the groups: n_sets must be at least {least}, or n_versions at "
            f"least {math.ceil((v - 1) / (b * (k - 1)))}."
        )
    return v, b, k, versions


def _blocks(v: int, b: int, k: int, rng: np.random.Generator) -> tuple[list[tuple[int, ...]], str]:
    """Return the sets, items numbered from 0, and how they were made: a BIBD if one is built, else a search."""
    replicates, rest = divmod(b * k, v)
    concurrences, extra = divmod(replicates * (k - 1), v - 1)
    if not rest and not extra and b >= v and _ruled_out(v, k, b, concurrences) is None:
        found = _construct(v, k, concurrences)
        if found is not None:
            return found[0], f"a balanced incomplete block design: {found[1]}"
    sets = [tuple(s) for s in _nearly_balanced(v, b, k, rng)]
    return sets, _evenness(sets, v)


def _evenness(sets: Sequence[Sequence[int]], v: int) -> str:
    """Return the words that say how evenly the pairs of a design that was searched for are shown."""
    together = _together(sets, v)[np.triu_indices(v, 1)]
    low, high = int(together.min()), int(together.max())
    regular = high - low <= 1 and len(sets) * len(sets[0]) % v == 0
    even = ", a regular graph design" if regular else ""
    return f"a search for evenly shown pairs: each pair of items is together {low} to {high} times{even}"


def _versions(blocks: list[tuple[int, ...]], v: int, versions: int, rng: np.random.Generator) -> list[pd.DataFrame]:
    """Return the sets of each version: the design with its items, sets and positions relabelled at random."""
    placed = _in_positions(blocks)
    frames = []
    for version in range(1, versions + 1):
        runs = _randomized(placed, v, rng, positions=True)
        frames.append(
            pd.DataFrame(
                {"version": version, "set": runs["block"], "position": runs["position"], "item": runs["treatment"]}
            )
        )
    return frames


def _groups(left: np.ndarray, right: np.ndarray) -> tuple[int, np.ndarray]:
    """Return the number of groups the links between left and right nodes make, and the group of each link."""
    return connected_components((left[:, None] == left) | (right[:, None] == right), directed=False)


def _exchange(left: np.ndarray, right: np.ndarray, gain: np.ndarray) -> tuple[int, int] | None:
    """Return two links whose right ends, exchanged, turn two groups into one; None when no two links do.

    When a group holds together without one of its links, that link and any link of another group do
    this. When no group has such a link, there are too few links to join the groups. The links are
    tried by ``gain``, the largest first.
    """
    n_groups, group = _groups(left, right)
    for one in np.argsort(-gain, kind="stable"):
        others = np.flatnonzero(group != group[one])
        if not others.size:
            break
        other = others[np.argmax(gain[others])]
        exchanged = right.copy()
        exchanged[[one, other]] = right[[other, one]]
        if _groups(left, exchanged)[0] < n_groups:
            return int(one), int(other)
    return None


def _joined(sets: Sequence[Sequence[int]], v: int) -> list[tuple[int, ...]]:
    """Return the sets with items exchanged between them until all are joined, or no exchange joins more.

    Each item is shown as often as before. The items that leave their sets are those most often
    together with the others of the set, so that the pairs stay even.
    """
    items = np.array(sets)
    number = np.repeat(np.arange(len(items)), items.shape[1])
    while True:
        gain = _together(items, v)[items[:, :, None], items[:, None, :]].sum(axis=2).ravel()
        pair = _exchange(number, items.ravel(), gain)
        if pair is None:
            return [tuple(s) for s in items.tolist()]
        items.ravel()[list(pair)] = items.ravel()[list(pair[::-1])]


def _join_versions(frames: list[pd.DataFrame], v: int) -> None:
    """Exchange the labels of two items of a version, in place, until the versions together join every item."""
    joined = True
    while joined:
        joined = False
        for w, frame in enumerate(frames):
            elsewhere = _item_groups(frames[:w] + frames[w + 1 :], v)
            pair = _exchange(elsewhere, _item_groups([frame], v), np.zeros(v))
            if pair is not None:
                one, other = (item + 1 for item in pair)
                frame["item"] = frame["item"].replace({one: other, other: one})
                joined = True


def _item_groups(frames: list[pd.DataFrame], v: int) -> np.ndarray:
    """Return the group of each item: the items that the sets of these versions join are in one."""
    sets = [s - 1 for frame in frames for _, s in frame.groupby("set")["item"]]
    return connected_components(_together(sets, v), directed=False)[1]


def _together(sets: Iterable[Any], v: int) -> np.ndarray:
    """Return the items-by-items count of the sets each pair is together in, with zeros on the diagonal."""
    together = np.zeros((v, v), dtype=int)
    for s in sets:
        together[np.ix_(s, s)] += 1
    np.fill_diagonal(together, 0)
    return together


def _nearly_balanced(v: int, b: int, k: int, rng: np.random.Generator) -> _Sets:
    """Return ``b`` sets of ``k`` of the ``v`` items, each shown as equally often as can be, the pairs made even.

    The sum of the squared pair counts is least when every pair is together floor or ceil of the
    average: that is the bound the search stops at, though no design need reach it.
    """
    slots, pairs = b * k * (k - 1) // 2, v * (v - 1) // 2
    low, extra = divmod(slots, pairs)
    bound = pairs * low**2 + extra * (2 * low + 1)
    best: _Sets = []
    least = math.inf
    for _ in range(_STARTS):
        order = rng.permutation(v)  # the items in turn, round and round: k in a row are distinct, as k < v
        sets = [[int(order[(s * k + j) % v]) for j in range(k)] for s in range(b)]
        total = _even_out(sets, v, rng)
        if total < least:
            best, least = sets, total
        if least == bound:
            break
    return best


def _even_out(sets: _Sets, v: int, rng: np.random.Generator) -> int:
    """Swap items between sets, in place, while the sum of the squared pair counts falls; return that sum.

    Item x of set A is swapped with item y of set B, neither in the other set, so each item stays shown as often.
    The pair counts of x fall by 1, and those of y rise by 1, with the items left in A alone; the reverse in B.
    With c the pair counts, half the change in the sum of squares is

        sum over z in A alone, not x, of (c[y, z] - c[x, z] + 1)
        + sum over w in B alone, not y, of (c[x, w] - c[y, w] + 1),

    worked out for every x and y of a pair of sets at once. Each swap lowers a whole number that cannot go below
    zero, so the search ends.
    """
    together = _together(sets, v)
    improved = True
    while improved:
        improved = False
        for a, c in rng.permutation(list(itertools.combinations(range(len(sets)), 2))):
            only_a = [t for t in sets[a] if t not in sets[c]]
            only_c = [t for t in sets[c] if t not in sets[a]]
            if not only_a:  # the same set twice
                continue
            cross = together[np.ix_(only_a, only_c)]
            change = (
                cross.sum(axis=0)[None, :]
                + cross.sum(axis=1)[:, None]
                - 2 * cross
                - together[np.ix_(only_a, only_a)].sum(axis=1)[:, None]
                - together[np.ix_(only_c, only_c)].sum(axis=1)[None, :]
                + 2 * (len(only_a) - 1)
            )
            i, j = np.unravel_index(np.argmin(change), change.shape)
            if change[i, j] < 0:
                for s in (sets[a], sets[c]):
                    together[np.ix_(s, s)] -= 1
                x, y = only_a[i], only_c[j]
                sets[a][sets[a].index(x)], sets[c][sets[c].index(y)] = y, x
                for s in (sets[a], sets[c]):
                    together[np.ix_(s, s)] += 1  # the diagonal is back at zero: each item left one set and joined one
                improved = True
    return int((together**2).sum()) // 2


def _counts_of(sets: pd.DataFrame, v: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the items-by-items table of times together (times shown on the diagonal) and items by positions."""
    shown = np.zeros((v, int(sets.groupby(["version", "set"]).ngroups)), dtype=int)
    shown[sets["item"].to_numpy() - 1, sets.groupby(["version", "set"]).ngroup().to_numpy()] = 1
    positions = np.zeros((v, k), dtype=int)
    np.add.at(positions, (sets["item"].to_numpy() - 1, sets["position"].to_numpy() - 1), 1)
    return shown @ shown.T, positions


def _spread(together: np.ndarray, positions: np.ndarray) -> dict[str, int]:
    """Return the least and the most of the times shown, the times together and the times in a position."""
    shown, pairs = np.diag(together), together[np.triu_indices(len(together), 1)]
    return {
        "shown_min": int(shown.min()),
        "shown_max": int(shown.max()),
        "together_min": int(pairs.min()),
        "together_max": int(pairs.max()),
        "position_min": int(positions.min()),
        "position_max": int(positions.max()),
    }


# --------------------------------------------------------------------------- the analysis
def maxdiff_counts(
    data: pd.DataFrame,
    item: str = "item",
    best: str = "best",
    worst: str = "worst",
    task: str | Sequence[str] = ("respondent", "set"),
) -> pd.DataFrame:
    """Count how often each item of a MaxDiff study was picked best and worst.

    The counts need no model, so they exist for one respondent, or for an item picked best every
    time, where :func:`maxdiff_analysis` has no finite scores to give.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per item shown: the set it was shown in, and whether it was picked best or worst.
    item : str
        The column of the item labels.
    best, worst : str
        The columns marking the item picked best and the item picked worst: 1 or True on that row,
        0 or False on the others. Each set has one of each, on different items.
    task : str or sequence of str
        The column or columns that together name one showing of a set to one respondent.

    Returns
    -------
    pandas.DataFrame
        By item: ``shown``, ``best``, ``worst`` and ``best_minus_worst`` as counts, and
        ``count_score``, best minus worst over the times shown, from -1 to 1.

    Raises
    ------
    ValueError
        If a column is missing, a mark is not 0 or 1, a set does not have exactly one best and one
        worst on different items, or a set shows an item twice or shows fewer than two.

    Examples
    --------
    Three items, two respondents, each shown the three pairs.

    >>> import pandas as pd
    >>> data = pd.DataFrame({
    ...     "respondent": [1] * 6 + [2] * 6,
    ...     "set": [1, 1, 2, 2, 3, 3] * 2,
    ...     "item": ["a", "b", "a", "c", "b", "c"] * 2,
    ...     "best": [1, 0, 1, 0, 1, 0] + [0, 1, 1, 0, 0, 1],
    ...     "worst": [0, 1, 0, 1, 0, 1] + [1, 0, 0, 1, 1, 0],
    ... })
    >>> maxdiff_counts(data)["best_minus_worst"].to_dict()
    {'a': 2, 'b': 0, 'c': -2}
    """
    codes, labels, _, is_best, is_worst = _choices(data, item, best, worst, task)
    shown = np.bincount(codes, minlength=len(labels))
    picked_best = np.bincount(codes[is_best], minlength=len(labels))
    picked_worst = np.bincount(codes[is_worst], minlength=len(labels))
    return pd.DataFrame(
        {
            "shown": shown,
            "best": picked_best,
            "worst": picked_worst,
            "best_minus_worst": picked_best - picked_worst,
            "count_score": (picked_best - picked_worst) / shown,
        },
        index=pd.Index(labels, name=item),
    )


def maxdiff_analysis(
    data: pd.DataFrame,
    item: str = "item",
    best: str = "best",
    worst: str = "worst",
    task: str | Sequence[str] = ("respondent", "set"),
    respondent: str | None = "respondent",
    conflevel: float = 0.95,
) -> dict[str, Any]:
    r"""Score the items of a MaxDiff study by the maximum-difference model, with the counts beside them.

    One set of scores is fitted to every respondent's choices. When respondents differ in taste,
    these pooled scores are flatter than the average of the respondents' own scores, as a logit
    model averaged over people is not the logit model of the average person. An item is flattened
    more the more the respondents differ about it, so the pooled scores rank the items as the
    average scores do only when the respondents differ about equally on every item. An item that
    some love and others reject can rank below one that all like a little, though its average score
    is higher, and its standard error does not show it. The spread over the respondents of an
    item's ``count_score``, from :func:`maxdiff_counts` on each respondent's rows, does: it is
    larger for such an item than for the others.

    The standard errors must allow one respondent's choices to be alike, which is why they are
    clustered on the respondent by default: in a simulation of 30 respondents whose scores differ,
    the 95% interval that takes every set as independent held the pooled scores 85% of the time,
    and the clustered one 95%.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per item shown: the set it was shown in, and whether it was picked best or worst.
    item : str
        The column of the item labels.
    best, worst : str
        The columns marking the item picked best and the item picked worst: 1 or True on that row,
        0 or False on the others. Each set has one of each, on different items.
    task : str or sequence of str
        The column or columns that together name one showing of a set to one respondent.
    respondent : str or None, default "respondent"
        The column naming the respondent. The standard errors are the sandwich estimate, clustered
        on the respondent, and the intervals use Student's t on the respondents less one degrees of
        freedom. ``None`` gives the model's own standard errors, with intervals from the normal
        distribution: they take every set shown as an independent draw from one set of scores.
    conflevel : float, default 0.95
        The confidence level of the scores' intervals.

    Returns
    -------
    dict[str, Any]
        ``scores``, a DataFrame by item with the ``score`` :math:`u_i` (they add to zero), its
        ``std_error``, and ``ci_low`` and ``ci_high``; ``covariance``, of the scores; ``counts``,
        as :func:`maxdiff_counts` gives them; ``n_tasks``, the sets shown; ``log_likelihood``; and
        ``log_likelihood_null``, with every score zero.

    Raises
    ------
    ValueError
        As :func:`maxdiff_counts`; or if the items fall into groups never shown together; or if
        there are too few respondents to cluster on: the clustered standard errors need as many
        respondents as items, or more.
    NoFiniteEstimateError
        If the scores have no finite estimate: the items split into two groups, and wherever a set
        showed items of both, the best came from the one and the worst from the other. One item
        picked best every time it was shown is the commonest case. :func:`maxdiff_counts` still
        gives the counts.

    Examples
    --------
    Two items shown together 20 times, the first picked best 15 times: the difference of the two
    scores is half the log of the odds, log(15 / 5) / 2.

    >>> import pandas as pd
    >>> data = pd.DataFrame({
    ...     "respondent": [r for r in range(20) for _ in range(2)],
    ...     "set": 1,
    ...     "item": ["a", "b"] * 20,
    ...     "best": [1, 0] * 15 + [0, 1] * 5,
    ...     "worst": [0, 1] * 15 + [1, 0] * 5,
    ... })
    >>> found = maxdiff_analysis(data)
    >>> found["scores"]["score"].round(4).to_dict()
    {'a': 0.2747, 'b': -0.2747}
    """
    _check_probability("conflevel", conflevel)
    counts = maxdiff_counts(data, item, best, worst, task)
    codes, labels, tasks, is_best, is_worst = _choices(data, item, best, worst, task)
    _check_connected(codes, tasks, labels)
    v = len(labels)
    coding = np.vstack([np.eye(v - 1), -np.ones(v - 1)])  # the scores add to zero: the last is minus the others' sum
    x, starts, picked, order = _pairs(codes, tasks, is_best, is_worst, coding)
    clusters, quantile = _clusters(data, respondent, tasks, order, conflevel, v - 1)
    try:
        fit = fit_conditional_logit(x, starts, picked, clusters)
    except NoFiniteEstimateError as error:
        raise NoFiniteEstimateError(
            "The scores have no finite estimate: the items split into two groups, and wherever a set showed items "
            "of both, the best was picked from the one and the worst from the other (an item picked best every time "
            "it was shown does this). maxdiff_counts still gives the counts."
        ) from error
    scores = coding @ fit["coefficients"]
    covariance = coding @ fit["covariance"] @ coding.T
    std_error = np.sqrt(np.diag(covariance))
    return {
        "scores": pd.DataFrame(
            {
                "score": scores,
                "std_error": std_error,
                "ci_low": scores - quantile * std_error,
                "ci_high": scores + quantile * std_error,
            },
            index=counts.index,
        ),
        "covariance": pd.DataFrame(covariance, index=counts.index, columns=list(labels)),
        "counts": counts,
        "n_tasks": len(starts),
        "log_likelihood": float(fit["log_likelihood"]),
        "log_likelihood_null": -float(np.log(np.diff(np.append(starts, len(x)))).sum()),
    }


def _clusters(
    data: pd.DataFrame, respondent: str | None, tasks: np.ndarray, order: np.ndarray, conflevel: float, n_fitted: int
) -> tuple[np.ndarray | None, float]:
    """Return each task's respondent, the tasks in ``order``, and the quantile of the intervals.

    The quantile is Student's t on the respondents less one, or the normal's with no respondent.
    The clustered covariance of ``n_fitted`` values is of full rank only with more respondents
    than that: the respondents' scores add to zero at the estimate.
    """
    if respondent is None:
        return None, float(stats.norm.ppf((1 + conflevel) / 2))
    _check_columns(data, [respondent])
    who = pd.DataFrame({"task": tasks, "respondent": data[respondent].to_numpy()}).drop_duplicates()
    if who["respondent"].isna().any() or who["task"].duplicated().any():
        raise ValueError(f"Each task must be one respondent's: {respondent!r} is missing or changes within a task.")
    clusters = who.sort_values("task")["respondent"].to_numpy()[order]
    n_respondents = len(np.unique(clusters))
    if n_respondents <= n_fitted:
        raise ValueError(
            f"Standard errors clustered on the respondent need more respondents than the {n_fitted} values "
            f"fitted, and there are {n_respondents}; respondent=None gives the model's own."
        )
    return clusters, float(stats.t.ppf((1 + conflevel) / 2, n_respondents - 1))


def _task_numbers(data: pd.DataFrame, by: list[str]) -> np.ndarray:
    """Return each row's task number, refusing data with no rows or a row that names no task."""
    if data.empty or bool(data[by].isna().any(axis=None)):
        raise ValueError(f"data must have rows, each with a value in {by}.")
    return data.groupby(by, sort=False).ngroup().to_numpy()


def _check_columns(data: pd.DataFrame, names: Sequence[str]) -> None:
    """Refuse a column that the data do not have."""
    missing = [name for name in names if name not in data.columns]
    if missing:
        raise ValueError(f"data has no column {missing}; its columns are {list(data.columns)}.")


def _choices(
    data: pd.DataFrame, item: str, best: str, worst: str, task: str | Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return each row's item code, the item labels, each row's task number, and the best and worst marks, checked."""
    by = [task] if isinstance(task, str) else list(task)
    _check_columns(data, [item, best, worst, *by])
    marks = []
    for name in (best, worst):
        values = pd.to_numeric(data[name], errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isin(values, (0.0, 1.0))):
            raise ValueError(f"Each value of {name!r} must be 0 or 1 (or False or True).")
        marks.append(values == 1)
    is_best, is_worst = marks
    codes, labels = pd.factorize(data[item], sort=True)
    tasks = _task_numbers(data, by)
    n_tasks = int(tasks.max()) + 1
    sizes = np.bincount(tasks, minlength=n_tasks)
    seen = pd.DataFrame({"task": tasks, "code": codes}).duplicated().to_numpy()
    wrong = (
        (np.bincount(tasks, weights=is_best, minlength=n_tasks) != 1)
        | (np.bincount(tasks, weights=is_worst, minlength=n_tasks) != 1)
        | (np.bincount(tasks, weights=is_best & is_worst, minlength=n_tasks) > 0)
        | (np.bincount(tasks, weights=seen, minlength=n_tasks) > 0)
        | (sizes < 2)
    )
    if wrong.any():
        first = data.loc[tasks == int(np.argmax(wrong)), by].iloc[0].tolist()
        raise ValueError(
            f"{int(wrong.sum())} of the {n_tasks} sets do not show two or more different items with one picked best "
            f"and another picked worst; the first is {dict(zip(by, first, strict=True))}."
        )
    return codes, np.asarray(labels), tasks, is_best, is_worst


def _check_connected(codes: np.ndarray, tasks: np.ndarray, labels: np.ndarray) -> None:
    """Refuse items that fall into groups never shown together: only differences within a group are estimable."""
    shown = np.zeros((len(labels), int(tasks.max()) + 1))
    shown[codes, tasks] = 1
    n_groups, group = connected_components(shown @ shown.T, directed=False)
    if n_groups > 1:
        groups = [labels[group == g].tolist() for g in range(n_groups)]
        raise ValueError(
            f"The items fall into {n_groups} groups never shown together, {groups}, so the scores of one group "
            "cannot be compared with those of another."
        )


def _pairs(
    codes: np.ndarray, tasks: np.ndarray, is_best: np.ndarray, is_worst: np.ndarray, coding: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the model's rows: for each task, every ordered pair of its items as (best, worst).

    A pair's row is the coded row of its best item less that of its worst. The tasks are taken size
    by size, so the last value returned is the task each block of rows belongs to.
    """
    by_task = np.argsort(tasks, kind="stable")
    codes, is_best, is_worst = codes[by_task], is_best[by_task], is_worst[by_task]
    sizes = np.bincount(tasks)
    first_row = np.r_[0, np.cumsum(sizes)[:-1]]
    rows, picked, order, n_pairs = [], [], [], []
    for size in np.unique(sizes):
        which = np.flatnonzero(sizes == size)
        at = first_row[which][:, None] + np.arange(size)  # the rows of each task of this size
        items = codes[at]
        best_item, worst_item = items[is_best[at]], items[is_worst[at]]
        p, q = np.nonzero(~np.eye(size, dtype=bool))
        rows.append((coding[items[:, p]] - coding[items[:, q]]).reshape(-1, coding.shape[1]))
        picked.append(((items[:, p] == best_item[:, None]) & (items[:, q] == worst_item[:, None])).ravel())
        order.append(which)
        n_pairs.append(np.full(len(which), size * (size - 1)))
    counts = np.concatenate(n_pairs)
    return np.vstack(rows), np.r_[0, np.cumsum(counts)[:-1]], np.concatenate(picked), np.concatenate(order)
