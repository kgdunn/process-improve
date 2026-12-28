# (c) Kevin Dunn, 2010-2026. MIT License.

"""Response surface designs: CCD, Box-Behnken, Definitive Screening Design.

All functions accept a list of ``Factor`` objects and return a raw coded
numpy array.  Post-processing is handled by ``designs_utils.build_design_result``.
"""

from __future__ import annotations

import itertools
import logging
import math
import warnings
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy import optimize

from process_improve._linalg import is_negligible, one_blas_thread, relative_tolerance
from process_improve._warnings import user_stacklevel
from process_improve.experiments._classical import bbdesign, ccdesign
from process_improve.experiments._finite_fields import MAX_ORDER, conference_matrix, conference_order_at_least
from process_improve.experiments._words import joined

if TYPE_CHECKING:
    from collections.abc import Callable

    from process_improve.experiments.factor import Factor

logger = logging.getLogger(__name__)


def dispatch_ccd(  # noqa: PLR0913
    factors: list[Factor],
    n_center_points: int = 3,
    alpha: str | float | None = None,
    cube: str = "full",
    generators: list[str] | None = None,
    resolution: int | None = None,
    n_replicates: int = 1,
    n_blocks: int | None = None,
    center_runs_per_block: list[int] | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate a Central Composite Design (CCD).

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors.
    n_center_points : int
        Number of center points (split between cube and axial portions).
    alpha : str, float, or None
        Axial distance: ``"rotatable"`` (``F ** 0.25`` for ``F`` cube runs),
        ``"face_centered"`` (1), ``"inscribed"`` (axial runs at +/-1, the cube
        shrunk inside a rotatable design), ``"spherical"`` (``k ** 0.5`` for ``k``
        factors, the distance of the cube's corners, so every run but the center
        runs lies on one sphere), ``"orthogonal"`` (the default: the
        distance that makes the quadratic columns mutually orthogonal, see
        :func:`orthogonal_alpha`), or a positive number used as the distance
        itself. Any other value raises ``ValueError``.
    cube : str
        How to build the cube (factorial) portion: ``"full"`` (default) uses
        the complete 2^k factorial; ``"fractional"`` uses a fractional factorial,
        keeping the run count practical for k >= 5. By default it must leave the full
        quadratic model estimable: of resolution V, or a small composite design whose
        cube aliases interactions only with main effects (Hartley, 1959); for two
        factors it is Hartley's half fraction ``I = AB``, six runs with the axial runs.
        A cube given by *generators* or *resolution* that aliases interactions in
        pairs is built with a warning; ``full_quadratic_estimable`` and
        ``aliased_interactions`` in the metadata say what it can estimate.
        ``"plackett_burman"`` (3 or more factors) takes the cube from ``k`` columns of
        a Plackett-Burman design, which for five factors and for seven or more has fewer
        runs than Hartley's (Draper, 1985; Draper and Lin, 1990; Box and Draper's Table
        15.12), and in at most two blocks: the smallest such design with enough runs
        for the full quadratic model, and ``k`` of its columns with which no coefficient
        of that model has more than 10 times the variance it would have were its term
        orthogonal to the others; when none of the sets tried does so well, the best of them,
        with a warning. ``largest_variance_inflation`` in the metadata gives the term
        with the largest such ratio, and the ratio; past 100, ``full_quadratic_estimable`` is
        False. ``plackett_burman_runs`` and ``columns`` (counted from 1) name the columns, and
        ``repeated_cube_runs`` counts the cube's runs that repeat another, which can be left out.
    generators : list[str] or None
        Explicit cube generators (e.g. ``["E=ABCD"]``), used only when
        ``cube="fractional"``.  When omitted, a minimum-aberration
        half-fraction is chosen automatically.
    resolution : int or None
        Desired minimum cube resolution, used only when ``cube="fractional"``
        and *generators* is not given.
    n_replicates : int
        How many times the cube and axial runs will be replicated (the center runs
        are not), which the orthogonal axial distance depends on.
    n_blocks : int or None
        Blocks the design will be run in: the axial runs in one, the cube runs in the
        others. Without *alpha*, the axial distance is then the one that blocks the
        design orthogonally (:func:`blocking_alpha`), recorded as ``alpha_rule``
        ``"orthogonal_blocks"``.
    center_runs_per_block : list[int] or None
        The center runs of each block, the cube blocks first and the axial block last,
        summing to *n_center_points*. ``None`` puts half of *n_center_points*, rounded
        down, with the cube runs and the rest with the axial runs; when the axial distance is chosen
        to block the design orthogonally, the cube runs take the number nearest to half that
        their blocks can share equally.

    Returns
    -------
    tuple[np.ndarray, dict]
        Coded design matrix and metadata: ``alpha_value``, the ratio of the axial
        distance to the cube's half-width (for the inscribed design, whose cube is
        shrunk, the axial runs sit at +/-1 and the cube at +/-1/alpha); ``face``, the
        geometry (``"circumscribed"``, ``"faced"`` or ``"inscribed"``); and
        ``alpha_rule``, how alpha was chosen (``"orthogonal"``, ``"rotatable"``,
        ``"face_centered"``, ``"inscribed"``, ``"spherical"``, ``"orthogonal_blocks"``
        or ``"user"``); ``rotatable``, False when the rule ``"rotatable"`` does not make the design so, as
        its cube is of resolution IV or less (a warning says it too);
        and ``axial_portion``, which rows are the axial runs and their center runs.

    Raises
    ------
    ValueError
        If fewer than two factors are given, or *alpha* or *cube* is not recognized.

    Notes
    -----
    Center points are embedded in the CCD structure itself (via ``ccdesign``'s
    ``center`` parameter).  The caller should set ``n_center_points=0`` in
    ``build_design_result`` to avoid adding duplicate center points.
    """
    if len(factors) < 2:
        raise ValueError(f"A central composite design needs at least 2 factors, got {len(factors)}.")
    if cube not in ("full", "fractional", "plackett_burman"):
        raise ValueError(f"cube must be 'full', 'fractional' or 'plackett_burman', got {cube!r}.")
    k = len(factors)
    _refuse_split_small_cube(cube, k, n_blocks)
    blocked = n_blocks is not None and n_blocks > 1 and alpha is None
    # The center runs with the cube runs and with the axial runs: as given block by block, or half and half.
    if center_runs_per_block is not None:
        n_center_cube = sum(center_runs_per_block[:-1])
    else:
        n_center_cube = _half_the_center_runs(n_center_points, (n_blocks or 2) - 1 if blocked else 1)
    centers = (n_center_cube, n_center_points - n_center_cube)

    def axial_distance(n_cube_runs: int) -> tuple[float, str]:
        """Return the axial distance for a cube of *n_cube_runs* runs, and the rule that chose it."""
        if blocked:  # with no axial distance asked for, the one that blocks the design orthogonally
            distance = blocking_alpha(n_replicates * n_cube_runs, centers[0], k, centers[1], n_replicates)
            return distance, "orthogonal_blocks"
        return _resolve_fractional_axial_distance(alpha, n_cube_runs, k, n_center_points, n_replicates)

    cube_meta: dict = {}
    if cube == "full" and not blocked:
        coded_matrix, meta = _full_ccd(k, centers, alpha, n_replicates)
        n_cube_runs = 2**k
    else:
        if cube == "fractional":
            cube_runs, cube_meta = _fractional_cube(factors, generators, resolution)
        elif cube == "plackett_burman":  # in two blocks, the cube portion and the axial portion
            cube_runs, cube_meta = _plackett_burman_cube(
                [f.name for f in factors],
                centers,
                lambda n: axial_distance(n)[0],
                two_blocks=n_blocks == 2,
                n_replicates=n_replicates,
            )
            _warn_of_inflated_variance(cube_meta)
        else:
            cube_runs = np.array(list(itertools.product((-1.0, 1.0), repeat=k)))[:, ::-1]
        distance, rule = axial_distance(len(cube_runs))
        coded_matrix = _stack_ccd(cube_runs, distance, centers)
        if k == 2 and cube == "fractional":
            cube_portion = len(cube_runs) + centers[0] if n_blocks == 2 else None
            cube_meta["full_quadratic_estimable"] = _hartley_fits(coded_matrix, cube_portion)
        meta = {
            "alpha_value": distance,
            "face": _geometry(distance),
            "alpha_rule": rule,
            **_warn_if_not_rotatable(rule, cube_runs, [f.name for f in factors]),
        }
        n_cube_runs = len(cube_runs)
    # Rows run cube, cube center runs, axial runs, axial center runs; mark the axial portion.
    axial = np.arange(len(coded_matrix)) >= n_cube_runs + centers[0]
    return coded_matrix, {**meta, **cube_meta, "axial_portion": axial.tolist()}


def _half_the_center_runs(n_center_points: int, n_cube_blocks: int) -> int:
    """Return the center runs that go with the cube: half, rounded down, or the nearest number its blocks can share.

    The blocks are orthogonal to the squares only when each cube block has as many center runs (Box and Hunter
    1957). Of two numbers as near, the cube takes the larger: six center runs in two cube blocks and an axial
    block are two in each.
    """
    half = n_center_points // 2
    if half % n_cube_blocks == 0:
        return half
    shared = range(0, n_center_points + 1, n_cube_blocks)
    return min(shared, key=lambda n: (abs(2 * n - n_center_points), -n))


def _full_ccd(
    k: int, centers: tuple[int, int], alpha: str | float | None, n_replicates: int
) -> tuple[np.ndarray, dict]:
    """Build a CCD on the full 2^k cube, with *alpha* as :func:`dispatch_ccd` takes it.

    *centers* is the number of center runs with the cube runs and with the axial runs.
    """
    n_center_points = sum(centers)
    kind = _axial_kind(alpha)
    rule = _ALPHA_NAMES[kind][0] if isinstance(kind, str) else "user"
    if kind == "spherical":
        kind = float(np.sqrt(k))
    elif kind == "orthogonal":
        r = n_replicates
        kind = orthogonal_alpha(r * 2**k, r * (2**k + 2 * k) + n_center_points, n_axial_replicates=r)

    if isinstance(kind, float):
        # An axial distance ccdesign cannot take: build the 2^k cube, the 2k axial runs and the center runs here.
        cube_runs = np.array(list(itertools.product((-1.0, 1.0), repeat=k)))[:, ::-1]
        coded_matrix = _stack_ccd(cube_runs, kind, centers)
        return coded_matrix, {"alpha_value": kind, "face": _geometry(kind), "alpha_rule": rule}

    face = {"faced": "faced", "inscribed": "inscribed"}.get(kind, "circumscribed")
    coded_matrix = ccdesign(k, center=centers, alpha="rotatable", face=face)
    if face == "inscribed":
        # The axial runs sit at +/-1 and the cube is shrunk to +/-1/alpha.
        cube_rows = coded_matrix[np.all(coded_matrix != 0, axis=1)]
        alpha_value = float(1.0 / np.min(np.abs(cube_rows)))
    else:
        alpha_value = float(np.max(np.abs(coded_matrix)))
    return coded_matrix, {"alpha_value": alpha_value, "face": face, "alpha_rule": rule}


def _geometry(alpha: float) -> str:
    """Name the geometry of a CCD whose cube is at +/-1 and axial runs at +/-alpha."""
    return "faced" if np.isclose(alpha, 1.0) else "circumscribed"


def orthogonal_alpha(n_cube_runs: int, n_runs: int, n_axial_replicates: int = 1) -> float:
    """Axial distance that makes the quadratic columns of a central composite design mutually orthogonal.

    ``alpha = (F * (sqrt(N) - sqrt(F)) ** 2 / (4 * s ** 2)) ** (1 / 4)`` for ``F`` cube runs,
    each axial point run ``s`` times, and ``N`` runs in all, center runs included (Box and
    Hunter 1957; Myers, Montgomery and Anderson-Cook, *Response Surface Methodology*,
    section 7.4, for ``s = 1``). With it the centered squared columns are orthogonal, so the
    quadratic coefficients are estimated independently of one another.

    The squares of two factors are both non-zero only on the cube runs, so their
    product sums to ``F``; each has the sum ``F + 2 s alpha**2``; the centered columns
    are orthogonal when ``F N = (F + 2 s alpha**2) ** 2``. A design replicated whole
    (``F``, ``s`` and ``N`` all times ``r``) keeps its alpha; one whose center runs are
    not replicated has relatively fewer of them, and a smaller alpha.

    Parameters
    ----------
    n_cube_runs : int
        Runs in the cube (factorial) portion, full or fractional, replicates included.
    n_runs : int
        Every run of the design: cube, axial and center runs.
    n_axial_replicates : int
        How many times each of the ``2k`` axial points is run.

    Returns
    -------
    float
        The axial distance in coded units.
    """
    gap = np.sqrt(n_runs) - np.sqrt(n_cube_runs)
    return float((n_cube_runs * gap**2 / (4 * n_axial_replicates**2)) ** 0.25)


#: Box and Hunter's (1957) rules for the number of center runs of a rotatable central composite design.
CENTER_POINT_RULES = ("uniform_precision", "orthogonal")


def ccd_center_points(
    rule: str,
    n_cube_runs: int,
    n_factors: int,
    n_replicates: int = 1,
    *,
    radius: float | None = None,
    rounded: bool = True,
) -> int | float:
    r"""Return the number of center runs of a rotatable central composite design by Box and Hunter's rule.

    In a rotatable CCD, with ``alpha = F ** 0.25`` for ``F`` cube runs, the variance of a prediction
    depends only on its distance from the center. The center runs set how it changes with that
    distance, through the design's pure fourth moment

    .. math::

        \lambda_4 = \frac{N F}{r\,(F + 2\sqrt{F})^2},

    with ``N`` runs in all, of which ``r (F + 2k)`` are the cube and axial runs (the design run
    ``r`` times, its center runs once) for ``k`` factors (Box and Hunter 1957; Myers, Montgomery and
    Anderson-Cook, *Response Surface Methodology*, section 7.4).

    - ``"uniform_precision"``: the variance at the center equals the variance one unit from it, in
      Box and Hunter's unit of distance: the root mean square of a factor over the runs. That needs
      :math:`\lambda_4 = (k + 3 + \sqrt{9k^2 + 14k - 7}) / (4(k + 2))`.
    - ``"orthogonal"``: :math:`\lambda_4 = 1`, which makes the centered squared columns orthogonal,
      so the quadratic coefficients are estimated independently of one another. The number is then
      :math:`r(4\sqrt{F} + 4 - 2k)`.

    With a *radius* :math:`\rho`, ``"uniform_precision"`` makes the variance at the center equal to the
    variance at that distance instead, in the coded units of the cube at :math:`\pm 1`. Box and Draper
    (2007, Exercise 15.3) write the variance of a rotatable design as
    :math:`V(\rho) = P + (2Q + 1/B)\rho^2 + R\rho^4`, with :math:`B` the sum of squares of a factor's
    column and :math:`D` the sum of products of two squared columns; :math:`V(0) = V(\rho)` then needs

    .. math::

        N = \frac{B^2 \{2(k + 2)D + \rho^2 (k - 1) B\}}{D \{2(k + 2)D + \rho^2 (k + 1) B\}}.

    Parameters
    ----------
    rule : str
        ``"uniform_precision"`` or ``"orthogonal"``.
    n_cube_runs : int
        ``F``, the runs of one copy of the cube, full or fractional.
    n_factors : int
        ``k``, the number of factors.
    n_replicates : int
        ``r``, how many times the cube and axial runs are run.
    radius : float or None
        For ``"uniform_precision"`` only: the distance from the center, in the cube's coded units, at
        which the variance equals the variance at the center. ``None`` takes Box and Hunter's unit.
    rounded : bool
        True rounds to the nearest whole run, at least 1. False returns the real solution, as a source
        prints it; below 0 it says that no number of center runs meets the rule.

    Returns
    -------
    int or float
        The number of center runs: an ``int`` when *rounded*, else a ``float``.

    Raises
    ------
    ValueError
        If *rule* is not one of :data:`CENTER_POINT_RULES`, or a *radius* is given that is not positive
        or for the ``"orthogonal"`` rule.

    Examples
    --------
    Box and Hunter's table for four factors, 16 cube runs:

    >>> ccd_center_points("uniform_precision", 16, 4), ccd_center_points("orthogonal", 16, 4)
    (7, 12)

    Box and Draper's Exercise 15.3, three factors: the same variance at the center and one unit out:

    >>> round(ccd_center_points("uniform_precision", 8, 3, radius=1.0, rounded=False), 2)
    4.58
    """
    if rule not in CENTER_POINT_RULES:
        msg = f"rule must be one of {CENTER_POINT_RULES}; got {rule!r}."
        raise ValueError(msg)
    if radius is not None and (rule != "uniform_precision" or not radius > 0):
        msg = f"radius must be positive, and only goes with rule='uniform_precision'; got {radius!r} for {rule!r}."
        raise ValueError(msg)
    k, r, root = n_factors, n_replicates, np.sqrt(n_cube_runs)
    if rule == "orthogonal":
        n_center = r * (4 * root + 4 - 2 * k)
    elif radius is None:
        lambda_4 = (k + 3 + np.sqrt(9 * k**2 + 14 * k - 7)) / (4 * (k + 2))
        n_center = lambda_4 * r * (n_cube_runs + 2 * root) ** 2 / n_cube_runs - r * (n_cube_runs + 2 * k)
    else:
        b, d = r * (n_cube_runs + 2 * root), r * n_cube_runs  # sum of x_i^2, and of x_i^2 x_j^2, over the runs
        n_runs = b**2 * (2 * (k + 2) * d + radius**2 * (k - 1) * b) / (d * (2 * (k + 2) * d + radius**2 * (k + 1) * b))
        n_center = n_runs - r * (n_cube_runs + 2 * k)
    return max(round(float(n_center)), 1) if rounded else float(n_center)


def blocking_alpha(
    n_cube_runs: int, n_center_cube: int, n_factors: int, n_center_axial: int, n_axial_replicates: int = 1
) -> float:
    """Axial distance at which a CCD's cube and axial blocks are orthogonal to the squares too.

    ``alpha**2 = F (2 k s + c_a) / (2 s (F + c_c))`` for ``F`` cube runs and ``c_c`` center
    runs in the cube blocks, ``k`` factors whose ``2k`` axial points are each run ``s``
    times, and ``c_a`` center runs in the axial block (Box and Hunter 1957; Montgomery,
    *Design and Analysis of Experiments*, section 11.4). Each block then holds the same
    fraction of every factor's sum of squares as of the runs. With two factors, a 2^2 cube
    and three center runs in each block it is ``sqrt(2)``, rotatable too.

    Parameters
    ----------
    n_cube_runs : int
        Runs in the cube portion, replicates included.
    n_center_cube : int
        Center runs in the cube blocks.
    n_factors : int
        Number of factors ``k``.
    n_center_axial : int
        Center runs in the axial block.
    n_axial_replicates : int
        How many times each axial point is run.

    Returns
    -------
    float
        The axial distance in coded units.
    """
    f, s = n_cube_runs, n_axial_replicates
    return float(np.sqrt(f * (2 * n_factors * s + n_center_axial) / (2 * s * (f + n_center_cube))))


def blocking_center_points(
    alpha: float, n_cube_runs: int, n_center_cube: int, n_factors: int, n_axial_replicates: int = 1
) -> float:
    """Return the center runs in the axial block at which a CCD's blocks are orthogonal for a chosen axial distance.

    The inverse of :func:`blocking_alpha`: ``c_a = 2 s alpha**2 (F + c_c) / F - 2 k s`` for ``F`` cube runs and
    ``c_c`` center runs in the cube blocks, ``k`` factors whose ``2k`` axial points are each run ``s`` times. It
    is real: a whole, non-negative number of runs is one the design can have at that alpha, and a negative one
    says that no number of axial-block center runs blocks it orthogonally (Box and Draper 2007, Section 15.3 and
    Exercise 15.8). With ``s`` replicates of the star run as ``s`` blocks, each holds ``c_a / s`` of them.

    Parameters
    ----------
    alpha : float
        The axial distance in coded units, positive.
    n_cube_runs : int
        Runs in the cube portion, replicates included.
    n_center_cube : int
        Center runs in the cube blocks.
    n_factors : int
        Number of factors ``k``.
    n_axial_replicates : int
        How many times each axial point is run.

    Returns
    -------
    float
        The center runs in the axial block or blocks, all together.

    Raises
    ------
    ValueError
        If *alpha* is not positive.

    Examples
    --------
    Box and Draper's Exercise 15.8: three factors, the cube in two blocks of four with two center runs each, the
    star run twice at the rotatable alpha 2**0.5. The star blocks need no center run:

    >>> blocking_center_points(2**0.5, 8, 4, 3, n_axial_replicates=2)
    0.0
    """
    if not alpha > 0:
        msg = f"alpha must be positive; got {alpha}."
        raise ValueError(msg)
    f, s = n_cube_runs, n_axial_replicates
    return float(round(2 * s * alpha**2 * (f + n_center_cube) / f - 2 * n_factors * s, 12))


def all_bias_distance(
    n_factors: int, n_cube_runs: int, n_center_points: int, region: str = "spherical", expand: float = 1.0
) -> float:
    """Return the distance of a two-level first-order design's corners for an all-bias design.

    When a first-order model is fitted but the true surface has curvature, the squared bias of the
    fitted values, averaged over a region of interest, is smallest when the design's second moments
    equal the region's (Box and Draper 2007, Section 6.2 and Appendix 6B). With ``n_a`` cube runs at
    +/- ``a`` on each factor and ``n_0`` center runs that sets ``a**2 = (1 + n_0 / n_a) m``, where
    ``m`` is the region's pure second moment: ``1 / (k + 2)`` over the unit sphere in ``k`` factors,
    and ``1 / 3`` over the cube of side 2. The variance of the fitted values is smallest with the
    corners far apart instead, so a design meant to balance the two is spread a little wider, by
    *expand*.

    Parameters
    ----------
    n_factors : int
        ``k``, the number of factors.
    n_cube_runs : int
        ``n_a``, the runs of the two-level factorial or fraction.
    n_center_points : int
        ``n_0``, the runs at the center.
    region : {"spherical", "cuboidal"}
        The region of interest: the sphere of radius 1, or the cube from -1 to 1 on each factor.
    expand : float
        The factor that spreads the all-bias design; Box and Draper suggest 1.15.

    Returns
    -------
    float
        ``a``, in the coded units of the region.

    Raises
    ------
    ValueError
        If *region* is not one of the two, or a count or *expand* is out of range.

    Examples
    --------
    Two factors, four cube runs and two center runs in the unit sphere (Box and Draper's Table 6B.1):

    >>> round(all_bias_distance(2, 4, 2), 3)
    0.612
    """
    moment = {"spherical": 1 / (n_factors + 2), "cuboidal": 1 / 3}.get(region)
    if moment is None:
        msg = f"region must be 'spherical' or 'cuboidal'; got {region!r}."
        raise ValueError(msg)
    if n_factors < 1 or n_cube_runs < 1 or n_center_points < 0 or not expand > 0:
        msg = (
            "n_factors and n_cube_runs must be at least 1, n_center_points at least 0 and expand positive; got "
            f"{n_factors}, {n_cube_runs}, {n_center_points} and {expand}."
        )
        raise ValueError(msg)
    return float(expand * np.sqrt((1 + n_center_points / n_cube_runs) * moment))


def all_bias_ccd(n_factors: int, n_cube_runs: int, region: str = "spherical", expand: float = 1.0) -> dict[str, float]:
    """Return the center runs and distances of an all-bias central composite design.

    A composite design fitted with a second-order model, when the true surface is of third order,
    has the smallest squared bias averaged over the region when its moments up to order 5 equal the
    region's (Box and Draper 2007, Appendix 7H). For ``n_a`` cube runs at +/- ``a`` and ``2k`` axial
    runs at +/- ``b`` that fixes all three:

    - over the unit sphere, ``n_0 = (n_a**0.5 + 2)**2 (k + 2) / (k + 4) - n_a - 2k``,
      ``a = (N / (n_a (k + 2) (k + 4)))**0.25`` and ``b = a n_a**0.25``, a rotatable design;
    - over the cube of side 2, ``n_0 = 4 (2 n_a / 5)**0.5 + 1.6 - 2k``, ``a = (N / (9 n_a))**0.25`` and
      ``b = (2 N / 45)**0.25``;

    with ``N = n_a + 2k + n_0``. To build the design, run a central composite design with
    ``alpha = axial_distance / cube_distance`` and the rounded center runs, and multiply its coded
    settings by ``cube_distance``.

    Parameters
    ----------
    n_factors : int
        ``k``, the number of factors.
    n_cube_runs : int
        ``n_a``, the runs of the two-level factorial or fraction.
    region : {"spherical", "cuboidal"}
        The region of interest: the sphere of radius 1, or the cube from -1 to 1 on each factor.
    expand : float
        The factor that spreads the cube and axial runs, as in :func:`all_bias_distance`; Box and
        Draper suggest 1.15 when variance and bias are of about the same size.

    Returns
    -------
    dict[str, float]
        ``n_center_points``, the real number of center runs, which can be below 0;
        ``n_center_points_rounded_up``, the whole number to run, at least 0; ``cube_distance``, ``a``;
        and ``axial_distance``, ``b``, both times *expand*.

    Raises
    ------
    ValueError
        If *region* is not one of the two, or *n_factors*, *n_cube_runs* or *expand* is out of range.

    Examples
    --------
    Two factors in the unit sphere (Box and Draper's Table 7H.1):

    >>> {key: round(value, 3) for key, value in all_bias_ccd(2, 4).items()}
    {'n_center_points': 2.667, 'n_center_points_rounded_up': 3, 'cube_distance': 0.577, 'axial_distance': 0.816}
    """
    if region not in ("spherical", "cuboidal"):
        msg = f"region must be 'spherical' or 'cuboidal'; got {region!r}."
        raise ValueError(msg)
    if n_factors < 1 or n_cube_runs < 1 or not expand > 0:
        msg = (
            "n_factors and n_cube_runs must be at least 1 and expand positive; got "
            f"{n_factors}, {n_cube_runs} and {expand}."
        )
        raise ValueError(msg)
    k, n_a = n_factors, n_cube_runs
    if region == "spherical":
        n_center = (np.sqrt(n_a) + 2) ** 2 * (k + 2) / (k + 4) - n_a - 2 * k
        cube = ((n_a + 2 * k + n_center) / (n_a * (k + 2) * (k + 4))) ** 0.25
        axial = cube * n_a**0.25
    else:
        n_center = 4 * np.sqrt(2 * n_a / 5) + 1.6 - 2 * k
        cube = ((n_a + 2 * k + n_center) / (9 * n_a)) ** 0.25
        axial = (2 * (n_a + 2 * k + n_center) / 45) ** 0.25
    return {
        "n_center_points": float(n_center),
        # rounded first, so that a whole number in floating point (3.0000000000000036) is not taken up to 4
        "n_center_points_rounded_up": max(math.ceil(round(float(n_center), 9)), 0),
        "cube_distance": float(expand * cube),
        "axial_distance": float(expand * axial),
    }


#: (mu4 - mu2**2) / mu2**2 of each weight function over the region: its excess spread of x**2.
_WEIGHT_KURTOSIS = {"uniform": 4 / 5, "normal": 2.0}


def optimum_spread(
    weight: str = "uniform", variance_fraction: float = 0.5, *, variance_share: float | None = None
) -> float:
    r"""Return the spread of a straight line's design that minimizes variance plus bias against a quadratic truth.

    A straight line fitted to a curve that is in truth quadratic has an error, averaged over the
    region with a weight function, of variance :math:`V` and squared bias :math:`B`. For a design
    symmetric about the center, with second moment :math:`m_2` against the weight function's
    :math:`\mu_2` and :math:`t = m_2 / \mu_2` (Box and Draper 2007, Section 13.5, Eq. 13.5.8):

    .. math::

        V = 1 + 1/t, \qquad B = \alpha^2 \mu_2^2 \{c + (t - 1)^2\},

    with :math:`c = (\mu_4 - \mu_2^2) / \mu_2^2`, 4/5 for a uniform weight and 2 for a normal one, and
    :math:`\alpha` the quadratic coefficient in units of :math:`\sigma / N^{1/2}`. The :math:`t` that
    minimizes :math:`V + B` satisfies :math:`2 \alpha^2 \mu_2^2 = 1 / \{t^2 (t - 1)\}`, so each fraction
    of variance in the total, :math:`V / (V + B)`, has one optimum spread. A fraction of 0, all bias, gives
    the all-bias spread 1; a fraction of 1, all variance, spreads the runs without limit.

    Parameters
    ----------
    weight : {"uniform", "normal"}
        The weight function over the region of interest.
    variance_fraction : float
        :math:`V / (V + B)` at the optimum, from 0 (all bias) up to, not including, 1.
    variance_share : float, optional
        The former name of *variance_fraction*: deprecated since 2.10.0, removed in 3.0.

    Returns
    -------
    float
        The spread :math:`(m_2 / \mu_2)^{1/2}`.

    Raises
    ------
    ValueError
        If *weight* is not one of the two, or *variance_fraction* is not in [0, 1).

    Examples
    --------
    Box and Draper's Table 13.1, variance and bias of equal size:

    >>> round(optimum_spread("uniform", 0.5), 2), round(optimum_spread("normal", 0.5), 2)
    (1.08, 1.16)
    """
    if variance_share is not None:
        warnings.warn(
            "process_improve.experiments.optimum_spread(variance_share=...) is deprecated since 2.10.0 and will be "
            "removed in 3.0; use variance_fraction instead.",
            DeprecationWarning,
            stacklevel=user_stacklevel(),
        )
        variance_fraction = variance_share
    excess = _WEIGHT_KURTOSIS.get(weight)
    if excess is None:
        msg = f"weight must be 'uniform' or 'normal'; got {weight!r}."
        raise ValueError(msg)
    if not 0 <= variance_fraction < 1:
        msg = f"variance_fraction must be at least 0 and below 1; got {variance_fraction}."
        raise ValueError(msg)
    if variance_fraction == 0:
        return 1.0

    def fraction_above_wanted(t: float) -> float:  # rises from 0 at t = 1 towards 1 as t grows
        variance, bias = 1 + 1 / t, (excess + (t - 1) ** 2) / (2 * t**2 * (t - 1))
        return variance / (variance + bias) - variance_fraction

    high = 2.0
    while fraction_above_wanted(high) < 0:
        high *= 2
    return float(np.sqrt(optimize.brentq(fraction_above_wanted, 1 + 1e-12, high, xtol=1e-14)))


#: Accepted spellings of each named axial distance.
_ALPHA_NAMES = {
    "faced": ("face_centered", "face centered", "face_centred", "ccf", "faced"),
    "inscribed": ("inscribed", "cci"),
    "rotatable": ("rotatable", "r"),
    "orthogonal": ("orthogonal", "o"),
    "spherical": ("spherical",),
}


def _axial_kind(alpha: str | float | None) -> str | float:
    """Resolve ``alpha`` to a key of ``_ALPHA_NAMES`` or a positive number.

    Raises
    ------
    ValueError
        For an unknown name or a non-positive number, instead of silently using the
        orthogonal distance.
    """
    if alpha is None:
        return "orthogonal"
    if isinstance(alpha, (int, float)) and not isinstance(alpha, bool):
        if not alpha > 0:
            raise ValueError(f"A numeric alpha (the axial distance) must be positive; got {alpha}.")
        return float(alpha)
    if isinstance(alpha, str):
        for kind, names in _ALPHA_NAMES.items():
            if alpha.lower() in names:
                return kind
    options = ", ".join(repr(names[0]) for names in _ALPHA_NAMES.values())
    raise ValueError(f"Unknown alpha {alpha!r} for a central composite design; use {options} or a positive number.")


def _resolve_fractional_axial_distance(
    alpha: str | float | None,
    n_cube_runs: int,
    k: int,
    n_center_points: int,
    n_replicates: int = 1,
) -> tuple[float, str]:
    """Axial (star-point) distance for a fractional-cube CCD.

    Mirrors the classical axial-distance formulas, but uses the actual number of
    fractional cube runs *n_cube_runs* in place of the full ``2**k``.

    Parameters
    ----------
    alpha : str, float, or None
        ``"face_centered"`` (alpha = 1), ``"rotatable"``
        (alpha = n_cube_runs ** 0.25), ``"spherical"`` (alpha = k ** 0.5), ``"orthogonal"`` / None
        (:func:`orthogonal_alpha`), or a numeric value used directly.
    n_cube_runs : int
        Number of runs in the (fractional) cube portion.
    k : int
        Number of factors.
    n_center_points : int
        Total number of center points, which count towards the run total in
        :func:`orthogonal_alpha`.
    n_replicates : int
        How many times the cube and axial runs will be replicated (the center runs are not).

    Returns
    -------
    tuple[float, str]
        The axial distance and the rule that chose it, recorded as ``alpha_rule``.
    """
    kind = _axial_kind(alpha)
    if isinstance(kind, float):
        return kind, "user"
    if kind == "faced":
        return 1.0, "face_centered"
    if kind == "rotatable":
        return float(n_cube_runs**0.25), "rotatable"
    if kind == "spherical":
        return float(np.sqrt(k)), "spherical"
    if kind == "inscribed":
        raise ValueError(
            "alpha='inscribed' is not supported with cube='fractional' or 'plackett_burman'; "
            "use 'face_centered', 'rotatable', 'spherical', 'orthogonal', or a numeric alpha."
        )

    r = n_replicates
    total = r * (n_cube_runs + 2 * k) + n_center_points
    return orthogonal_alpha(r * n_cube_runs, total, n_axial_replicates=r), "orthogonal"


def _aliased_interactions(cube: np.ndarray, names: list[str]) -> list[str]:
    """Return the pairs of two-factor interactions whose columns in the cube are the same, or opposite in sign."""
    pairs = list(itertools.combinations(range(cube.shape[1]), 2))
    products = np.column_stack([cube[:, i] * cube[:, j] for i, j in pairs])
    same = np.isclose(np.abs(products.T @ products), cube.shape[0])
    label = [f"{names[i]}:{names[j]}" for i, j in pairs]
    return [f"{label[a]} = {label[b]}" for a, b in zip(*np.nonzero(np.triu(same, k=1)), strict=True)]


def _fractional_cube(
    factors: list[Factor], generators: list[str] | None, resolution: int | None
) -> tuple[np.ndarray, dict]:
    """Build the fractional factorial cube of a CCD.

    The cube is generated by reusing
    :func:`process_improve.experiments.designs_screening.dispatch_fractional_factorial`.
    Without *generators* or *resolution*, it is the minimum-aberration half-fraction (the
    last factor the product of all the others).

    The composite design estimates the full quadratic model when no two of the cube's
    two-factor interactions are aliased with each other (Hartley, 1959): a cube of
    resolution V or more, or a small composite design such as the half fraction of three
    factors, where a main effect is aliased with an interaction that the axial runs then
    separate. A cube asked for by *generators* or *resolution* that aliases interactions in
    pairs is built, with a warning, for a model that holds one interaction of each pair.
    Two factors take Hartley's half fraction ``I = AB``, two runs whose main effects only
    the axial runs tell apart.

    Returns
    -------
    tuple[np.ndarray, dict]
        The cube runs, and ``cube``, ``generators_used``, ``defining_relation``,
        ``resolution``, ``full_quadratic_estimable`` and ``aliased_interactions`` (the
        pairs of interactions the cube cannot tell apart) for the metadata.

    Raises
    ------
    ValueError
        For generators or a resolution with two factors, a cube that aliases main effects
        with each other in three or more factors, or a default half fraction that aliases
        interactions in pairs.
    """
    from process_improve.experiments.designs_screening import dispatch_fractional_factorial  # noqa: PLC0415

    factor_names = [f.name for f in factors]
    asked = generators is not None or resolution is not None
    if len(factors) == 2:
        if asked:
            raise ValueError(
                "A fractional cube of two factors is Hartley's half fraction I = AB; it takes no generators."
            )
        # Hartley's (1959) six points: the main effects aliased in the cube, and told apart by the axial runs.
        first, second = factor_names
        return np.array([[-1.0, -1.0], [1.0, 1.0]]), {
            "cube": "fractional",
            "generators_used": [f"{second}={first}"],
            "defining_relation": [f"I={joined(factor_names, factor_names)}"],
            "resolution": 2,
            "full_quadratic_estimable": True,
            "aliased_interactions": [],
        }
    if not asked:
        generators = [f"{factor_names[-1]}={joined(factor_names[:-1], factor_names)}"]
    cube, frac_meta = dispatch_fractional_factorial(factors, resolution=resolution, generators=generators)
    res = frac_meta.get("resolution")  # 3 or more: dispatch_fractional_factorial refuses generators that alias mains
    aliased = _aliased_interactions(cube, factor_names)
    if aliased and not asked:
        raise ValueError(
            f"The half fraction of {len(factors)} factors aliases two-factor interactions in pairs "
            f"({', '.join(aliased[:3])}{', ...' if len(aliased) > 3 else ''}), so the full quadratic model is not "
            "estimable. Supply generators that alias interactions only with main effects (a small composite "
            "design), a resolution of 5 or more, or use cube='full'."
        )
    if aliased:
        logger.warning(
            "The CCD's fractional cube aliases %d pairs of two-factor interactions (%s): the full quadratic model "
            "is not estimable, only a model with one interaction of each pair.",
            len(aliased),
            ", ".join(aliased[:3]) + (", ..." if len(aliased) > 3 else ""),
        )
    return cube, {
        "cube": "fractional",
        "generators_used": frac_meta.get("generators_used") or generators,
        "defining_relation": frac_meta.get("defining_relation"),
        "resolution": res,
        "full_quadratic_estimable": not aliased,
        "aliased_interactions": aliased,
    }


#: The first sets of columns of one Plackett-Burman design tried for a small composite cube before a larger design.
#: For 3 to 25 factors, 50 sets find a cube of the same size as 500 do, and in a tenth of the time.
_COLUMN_SETS_TRIED = 50
#: The sets drawn at random that are tried after them, when all of the first inflate a variance past the limit below.
_DRAWN_COLUMN_SETS_TRIED = 200

#: The first set of columns that inflates no coefficient's variance past this is taken, and a design past it warns:
#: the usual limit for a variance inflation factor.
_LARGE_INFLATION = 10.0
#: Past this inflation a coefficient counts as one the design does not estimate, as an effect is not clear in
#: ``evaluate_design``: the other terms reproduce its column with a multiple correlation above 0.995.
_INESTIMABLE_INFLATION = 100.0

#: The Plackett-Burman designs tried for a small composite cube, the smallest first.
_DESIGNS_TRIED = 4


def _plackett_burman_cube(
    names: list[str],
    centers: tuple[int, int],
    axial_distance: Callable[[int], float],
    *,
    two_blocks: bool = False,
    n_replicates: int = 1,
) -> tuple[np.ndarray, dict]:
    """Return the cube of a small composite design: a column of a Plackett-Burman design for each of *names*.

    The design is the smallest Plackett-Burman design with at least as many runs, with the
    ``2k`` axial runs and the *centers*, as the full quadratic model has terms. *axial_distance* gives
    the axial distance for a cube of that many runs, *n_replicates* how often the cube and axial runs
    are made, and *two_blocks* adds a mean for the cube portion, as when the cube and axial portions
    are two blocks. A larger design is tried when none of the first ``_COLUMN_SETS_TRIED`` sets of columns
    fits the model: the saturated 28-run design for eight factors is one.

    The columns are chosen by the largest variance inflation of a coefficient of the quadratic model in the
    composite design (:func:`_variance_inflation`), as a set that fits can still leave two terms almost alike:
    the first set, in lexicographic order and then of those drawn at random, that inflates none past
    ``_LARGE_INFLATION``, or else the set that inflates its worst one least.

    Raises
    ------
    ValueError
        For fewer than 3 factors, for a design with every run on one sphere, or when no
        design tried fits the model.
    """
    from process_improve.experiments.designs_screening import (  # noqa: PLC0415
        _plackett_burman_matrix,
        plackett_burman_runs,
    )

    k = len(names)
    if k < 3:
        raise ValueError(
            "A Plackett-Burman cube needs at least 3 factors; for 2, cube='fractional' gives Hartley's design."
        )
    # The center runs are one setting, so with the axial runs they add at most 2k + 1 to the rank.
    n_runs = plackett_burman_runs(max(k, (k + 1) * (k + 2) // 2 - 2 * k - min(1, sum(centers)) - 1))
    for _ in range(_DESIGNS_TRIED):
        design, _construction = _plackett_burman_matrix(n_runs)
        distance = axial_distance(n_runs)
        if not sum(centers) and np.isclose(distance**2, k):
            raise ValueError(
                f"With no center run and the axial runs at {k} ** 0.5, every run of a composite design on a "
                f"Plackett-Burman cube lies on one sphere: the squares add up to {k} times the intercept, so the "
                "full quadratic model does not fit. Add a center run, or give alpha another value."
            )
        star = _stack_ccd(np.empty((0, k)), distance, (0, 0))
        cube_portion = n_replicates * n_runs + centers[0] if two_blocks else None

        def finished(columns: tuple[int, ...], design: np.ndarray = design, star: np.ndarray = star) -> np.ndarray:
            """Return the runs as they will be made: the cube, its center runs, the axial runs and theirs."""
            cube, axial = (np.tile(runs, (n_replicates, 1)) for runs in (design[:, columns], star))
            return np.vstack([cube, np.zeros((centers[0], k)), axial, np.zeros((centers[1], k))])

        with one_blas_thread():
            chosen = _least_inflated_columns(design.shape[1], names, finished, cube_portion)
        if chosen is not None:
            columns, worst, term = chosen
            cube = design[:, columns]
            return cube, {
                "cube": "plackett_burman",
                "plackett_burman_runs": n_runs,
                "columns": [c + 1 for c in columns],
                "repeated_cube_runs": n_runs - len(np.unique(cube, axis=0)),
                "full_quadratic_estimable": worst <= _INESTIMABLE_INFLATION,
                "largest_variance_inflation": {term: worst},
            }
        largest, n_runs = n_runs, plackett_burman_runs(n_runs)
    raise ValueError(
        f"No Plackett-Burman cube of up to {largest} runs tried here gives a composite design of {k} factors that "
        "fits the full quadratic model at this axial distance and these center runs; use cube='fractional'."
    )


def _least_inflated_columns(
    n_columns: int, names: list[str], finished: Callable[[tuple[int, ...]], np.ndarray], cube_portion: int | None
) -> tuple[tuple[int, ...], float, str] | None:
    """Return the columns of a small composite cube, the largest variance inflation with them, and its term.

    ``finished`` gives the composite design's runs for a set of columns. The first set that inflates no variance
    past ``_LARGE_INFLATION`` is taken: the first in lexicographic order, then sets drawn at random. When none
    does, the set of the smallest largest inflation is. None says that no set of the first ones fits the model.
    """
    # Fixed sample: sets of columns to try, so the same call takes the same columns.
    k, rng = len(names), np.random.default_rng(0)
    first = itertools.islice(itertools.combinations(range(n_columns), k), _COLUMN_SETS_TRIED)
    drawn = (tuple(sorted(rng.choice(n_columns, k, replace=False).tolist())) for _ in range(_DRAWN_COLUMN_SETS_TRIED))
    best = None
    for sets in (first, drawn):
        for columns in sets:
            inflation = _largest_inflation(finished(columns), names, cube_portion)
            if inflation is None:
                continue
            if best is None or inflation[0] < best[1] - relative_tolerance(best[1]):  # by more than rounding
                best = (columns, *inflation)
            if inflation[0] <= _LARGE_INFLATION + relative_tolerance(_LARGE_INFLATION):
                return best
        if best is None:
            return None
    return best


def _largest_inflation(runs: np.ndarray, names: list[str], cube_portion: int | None) -> tuple[float, str] | None:
    """Return the largest variance inflation of a coefficient of the full quadratic model, and its term, or None.

    A coefficient's variance inflation is its variance over what it would be were its column orthogonal to the
    others: ``1 / (1 - R^2)`` of its column on theirs, and on the mean of the first *cube_portion* runs if given.
    None says that the runs do not fit the model.
    """
    if not _fits_the_quadratic(runs, cube_portion):
        return None
    k = len(names)
    pairs = list(itertools.combinations(range(k), 2))
    terms = [runs, *(runs[:, [i]] * runs[:, [j]] for i, j in pairs), runs**2]
    if cube_portion is not None:
        terms.append((np.arange(len(runs)) < cube_portion).astype(float)[:, None])
    columns = np.hstack(terms)
    columns = columns - columns.mean(axis=0)
    labels = [*names, *(f"{names[i]}:{names[j]}" for i, j in pairs), *(f"{name}^2" for name in names)]
    inflation = (np.linalg.pinv(columns / np.linalg.norm(columns, axis=0)) ** 2).sum(axis=1)[: len(labels)]
    # Terms alike by symmetry differ by rounding: the first of them is named.
    worst = int(np.flatnonzero(inflation >= inflation.max() - relative_tolerance(inflation))[0])
    return float(inflation[worst]), labels[worst]


def _warn_of_inflated_variance(meta: dict) -> None:
    """Warn when a composite design on a Plackett-Burman cube estimates a coefficient of the quadratic model poorly."""
    [(term, inflation)] = meta["largest_variance_inflation"].items()
    if inflation <= _LARGE_INFLATION + relative_tolerance(_LARGE_INFLATION):
        return
    consequence = (
        "The full quadratic model fits, but with that much less precision."
        if meta["full_quadratic_estimable"]
        else "The other terms almost reproduce its column, so the full quadratic model is not usefully estimable."
    )
    warnings.warn(
        f"This composite design on a {meta['plackett_burman_runs']}-run Plackett-Burman cube estimates {term} with "
        f"{inflation:.3g} times the variance it would have were it orthogonal to the other terms of the full "
        f"quadratic model, the most of any term, with the best of the sets of columns tried. {consequence} Use "
        "cube='fractional' or 'full' for a more precise design.",
        UserWarning,
        stacklevel=user_stacklevel(),
    )


def _warn_if_not_rotatable(rule: str, cube: np.ndarray, names: list[str]) -> dict[str, bool]:
    """Warn when the rule ``"rotatable"`` does not make a composite design on this cube rotatable, and record it.

    It does when no product of one to four different factors has a sum over the cube, as holds for a full
    factorial and a fraction of resolution V (Box and Hunter 1957). A smaller cube aliases a main effect or an
    interaction with an interaction, and the axial runs, each with one factor off its center, cannot undo that.
    """
    if rule != "rotatable":
        return {}
    k = cube.shape[1]
    pairs = list(itertools.combinations(range(k), 2))
    products = np.column_stack([np.ones(len(cube)), cube, *(cube[:, i] * cube[:, j] for i, j in pairs)])
    sums = np.abs(products.T @ products[:, k + 1 :])  # of one to four different factors, as a square x_i^2 is 1
    sums[k + 1 + np.arange(len(pairs)), np.arange(len(pairs))] = 0.0  # a product with itself
    if is_negligible(sums, len(cube)).all():
        return {}
    effect, pair = np.unravel_index(int(sums.argmax()), sums.shape)
    labels = ["the mean", *names, *(f"{names[i]}:{names[j]}" for i, j in pairs)]
    warnings.warn(
        f"This composite design has the axial distance that makes a design rotatable, {len(cube)} ** 0.25, but it is "
        f"not rotatable: its {len(cube)}-run cube aliases {labels[int(effect)]} with {labels[k + 1 + int(pair)]}, "
        "wholly or in part, so the variance of a prediction depends on the direction from the center as well as on the "
        "distance. Box and Hunter's numbers of center runs ('uniform_precision' and 'orthogonal') hold for a "
        "rotatable design only. Use cube='full', or a fraction of resolution V or more.",
        UserWarning,
        stacklevel=user_stacklevel(),
    )
    return {"rotatable": False}


def _refuse_split_small_cube(cube: str, k: int, n_blocks: int | None) -> None:
    """Raise for more than two blocks of a composite design on a Plackett-Burman or a two-run cube."""
    if (n_blocks or 1) > 2 and (cube == "plackett_burman" or (cube == "fractional" and k == 2)):
        raise ValueError(
            f"A small composite design on a {'Plackett-Burman' if k > 2 else 'two-run'} cube is blocked as its cube "
            f"and its axial runs, n_blocks=2: no interaction can split its cube without being lost; got {n_blocks}."
        )


def _hartley_fits(runs: np.ndarray, cube_portion: int | None) -> bool:
    """Return whether Hartley's two-factor composite design fits the full quadratic model, and warn when not.

    *cube_portion* is the number of runs in the cube block when the cube and axial portions are two blocks.
    """
    fits = _fits_the_quadratic(runs, cube_portion)
    if not fits:
        warnings.warn(
            "Hartley's two-factor composite design does not fit the full quadratic model here: its two cube runs "
            "and four axial runs need a center run, and in two blocks a center run with the cube runs "
            "(center_runs_per_block), or the cube block's mean is the interaction.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    return fits


def _fits_the_quadratic(runs: np.ndarray, cube_portion: int | None = None) -> bool:
    """Return whether *runs* fit the full quadratic model, with a mean for the first *cube_portion* runs if given."""
    from process_improve.experiments.design_measures import model_matrix  # noqa: PLC0415

    terms = cast("np.ndarray", model_matrix(runs, ["numeric"] * runs.shape[1], "quadratic"))  # no gap: never None
    if cube_portion is not None:
        terms = np.column_stack([terms, np.arange(len(runs)) < cube_portion])
    return int(np.linalg.matrix_rank(terms)) == terms.shape[1]


def _stack_ccd(cube: np.ndarray, axial_distance: float, centers: tuple[int, int]) -> np.ndarray:
    """Stack a CCD: the cube, its center runs, the ``2k`` axial runs, their center runs.

    *centers* is the number of center runs with the cube runs and with the axial runs, so
    each portion can be a block of its own.
    """
    k = cube.shape[1]
    star = np.zeros((2 * k, k))
    for i in range(k):
        star[2 * i : 2 * i + 2, i] = (-axial_distance, axial_distance)
    return np.vstack([cube, np.zeros((centers[0], k)), star, np.zeros((centers[1], k))])


def _cyclic_blocks(base: tuple[int, ...], k: int) -> tuple[tuple[int, ...], ...]:
    """Develop the block ``base`` cyclically modulo ``k``: the ``k`` blocks ``base + i``."""
    return tuple(tuple(sorted((j + i) % k for j in base)) for i in range(k))


#: Box and Behnken's (1960) blocks, Table 4: each block carries a two-level factorial in the
#: factors it names, with every other factor at its center. Factors are numbered from 0 here,
#: from 1 in the paper. Six, nine, ten, twelve and sixteen factors use partially balanced
#: designs (two pairs of factors can meet in a different number of blocks); seven and eleven
#: use balanced ones. All are as printed; seven factors are the Fano plane's lines in the order of
#: Box and Draper's Table 15.9, so its 62 runs match without relabeling a factor. Pairing every two
#: factors, as ``bbdesign`` does for any k, gives the published design for three to five
#: factors but more runs from six on: 60, 84 and 144 instead of 48, 56 and 120 at 6, 7 and 9.
_BOX_BEHNKEN_BLOCKS: dict[int, tuple[tuple[int, ...], ...]] = {
    6: ((0, 1, 3), (1, 2, 4), (2, 3, 5), (0, 3, 4), (1, 4, 5), (0, 2, 5)),
    7: ((3, 4, 5), (0, 5, 6), (1, 4, 6), (0, 1, 3), (2, 3, 6), (0, 2, 4), (1, 2, 5)),
    # Five sets of three blocks; the fifth repeats the first, so the pairs within a block of
    # the first set (the paper's first associates) meet twice.
    9: (
        *((0, 3, 6), (1, 4, 7), (2, 5, 8)),
        *((0, 1, 2), (3, 4, 5), (6, 7, 8)),
        *((0, 4, 8), (2, 3, 7), (1, 5, 6)),
        *((0, 5, 7), (1, 3, 8), (2, 4, 6)),
        *((0, 3, 6), (1, 4, 7), (2, 5, 8)),
    ),
    10: (
        (1, 5, 6, 9),
        (0, 1, 4, 9),
        (1, 2, 6, 7),
        (1, 3, 5, 8),
        (0, 7, 8, 9),
        (2, 3, 4, 9),
        (0, 3, 6, 7),
        (2, 4, 6, 8),
        (0, 2, 5, 8),
        (3, 4, 5, 7),
    ),
    11: _cyclic_blocks((0, 1, 2, 4, 7), 11),
    12: _cyclic_blocks((0, 1, 4, 6), 12),
    # Six sets of four blocks, each set a partition of the sixteen factors.
    16: (
        *((0, 1, 5, 8), (2, 3, 7, 10), (4, 9, 12, 13), (6, 11, 14, 15)),
        *((1, 2, 6, 9), (0, 3, 4, 11), (5, 10, 13, 14), (7, 8, 12, 15)),
        *((1, 4, 5, 12), (3, 6, 7, 14), (0, 8, 9, 13), (2, 10, 11, 15)),
        *((2, 5, 6, 13), (0, 4, 7, 15), (1, 9, 10, 14), (3, 8, 11, 12)),
        *((0, 2, 12, 14), (1, 3, 13, 15), (4, 6, 8, 10), (5, 7, 9, 11)),
        *((3, 5, 9, 15), (2, 4, 8, 14), (0, 6, 10, 12), (1, 7, 11, 13)),
    ),
}

#: Factor counts whose blocks of five carry the half fraction ``x1 x2 x3 x4 x5 = +1`` (Table 4,
#: design 8) rather than the full 2^5 factorial.
_BOX_BEHNKEN_HALF_FRACTION = frozenset({11})


def dispatch_box_behnken(
    factors: list[Factor],
    n_center_points: int = 3,
) -> tuple[np.ndarray, dict]:
    """Generate a Box-Behnken design.

    Three to five factors: a two-level factorial in every pair of factors
    (``bbdesign``), which is the published design. Six, seven, nine, ten, eleven, twelve
    and sixteen factors: the published blocks in ``_BOX_BEHNKEN_BLOCKS`` (48, 56, 120,
    160, 176, 192 and 384 runs plus center points). Box and Behnken published no design
    for eight, thirteen to fifteen, or more than sixteen factors: these pair every two
    factors, and ``metadata["construction"]`` says ``"all_pairs"``.

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors (requires at least 3).
    n_center_points : int
        Number of center point replicates.

    Returns
    -------
    tuple[np.ndarray, dict]
        Coded design matrix (-1 / 0 / +1) and metadata with the ``construction``.

    Notes
    -----
    Center points are embedded in the BB structure.  The caller should set
    ``n_center_points=0`` in ``build_design_result``.

    References
    ----------
    Box, G. E. P. and Behnken, D. W. (1960). Some new three level designs for the study
    of quantitative variables. *Technometrics*, 2(4), 455-475.
    """
    k = len(factors)
    if k < 3:
        raise ValueError("Box-Behnken designs require at least 3 factors.")
    blocks = _BOX_BEHNKEN_BLOCKS.get(k)
    if blocks is None:
        construction = "published_pairs" if k <= 5 else "all_pairs"
        return bbdesign(k, center=n_center_points), {"construction": construction}
    half = k in _BOX_BEHNKEN_HALF_FRACTION
    rows = []
    for block in blocks:
        for corner in itertools.product((-1.0, 1.0), repeat=len(block)):
            if half and np.prod(corner) < 0:
                continue
            row = np.zeros(k)
            row[list(block)] = corner
            rows.append(row)
    rows.extend(np.zeros(k) for _ in range(n_center_points))
    size = {3: "three", 4: "four", 5: "five"}[len(blocks[0])]
    return np.asarray(rows), {"construction": f"published_blocks_of_{size}"}


def dsd_conference_order(n_factors: int) -> int:
    """Return the order of the conference matrix a definitive screening design for ``n_factors`` factors is built from.

    ``n_factors`` itself when it is even and ``n_factors + 1`` when it is odd, stepped up
    to the next order where a conference matrix can be built: none exists at 22 or 34,
    so 21 and 22 factors use order 24, and 33 and 34 factors use order 38 (36 needs a
    construction not implemented here). The extra columns are fake factors, dropped
    from the design.

    Raises
    ------
    ValueError
        For fewer than 3 factors.
    """
    if n_factors < 3:
        raise ValueError("Definitive Screening Designs require at least 3 factors.")
    return conference_order_at_least(n_factors + n_factors % 2)


#: The smallest conference order a DSD takes when no ``budget`` is given. The minimal design in 3 or
#: 4 factors has 9 runs, too few to fit a full quadratic model in any 3 of them; the design of
#: order 6 has 13 runs, its extra columns fake factors, and fits one in every 3 of them.
_DSD_SMALLEST_DEFAULT_ORDER = 6


def dsd_run_count(n_factors: int, n_categorical: int = 0, categorical_method: str = "dsd") -> int:
    """Return the number of runs in the definitive screening design for ``n_factors`` factors, without a budget.

    ``2m + 1`` for the conference order ``m`` of :func:`dsd_conference_order`: the familiar
    ``2k + 1`` for even ``k`` and ``2k + 3`` for odd ``k``, except where the order steps up.
    3 or 4 factors take order 6, 13 runs, rather than the minimal 9 (see :func:`dispatch_dsd`).
    Two-level categorical factors (counted in ``n_factors``) need two center runs instead
    of one (Jones and Nachtsheim 2013), and four with the ORTH-augment method
    (``categorical_method="orth"``) when there are two or more of them.

    Examples
    --------
    >>> dsd_run_count(6), dsd_run_count(7), dsd_run_count(22), dsd_run_count(6, n_categorical=2)
    (13, 17, 49, 14)
    >>> dsd_run_count(3), dsd_run_count(4)
    (13, 13)
    >>> dsd_run_count(6, n_categorical=2, categorical_method="orth")
    16
    """
    order = max(dsd_conference_order(n_factors), _DSD_SMALLEST_DEFAULT_ORDER)
    return 2 * order + _dsd_centre_runs(n_categorical, categorical_method)


#: Jones and Nachtsheim's (2011) definitive screening designs of ``2k + 1`` runs for an odd number
#: ``k`` of factors, from their Figure 1: one word per run, ``+`` and ``-`` for +1 and -1, the center
#: run last. No conference matrix has an odd order, so the authors found these by coordinate exchange;
#: they keep the fold-over structure, but their main effects are correlated.
_DSD_2011_ODD: dict[int, str] = {
    5: "0++-- 0--++ +0--+ -0++- +-0+- -+0-+ +-+0+ -+-0- ++++0 ----0 00000",
    7: "0+-+-+- 0-+-+-+ -0+-++- +0-+--+ +-0++++ -+0---- +--0+-- -++0-++ --++0-- ++--0++ -+-++0+ +-+--0- "
    "+++++-0 -----+0 0000000",
    9: "0++++++++ 0-------- +0+-+--+- -0-+-++-+ -+0-+-+-- +-0+-+-++ --+0+---+ ++-0-+++- +-+-0++-- -+-+0--++ "
    "----+0+++ ++++-0--- ++--++0-+ --++--0+- ---+++-0- +++---+0+ -++--+-+0 +--++-+-0 000000000",
    11: "0-+-----+-+ 0+-+++++-+- -0--+----++ +0++-++++-- --0++++---+ ++0----+++- ---0-++-++- +++0+--+--+ "
    "+--+0+-++++ -++-0-+---- --++-0-+-+- ++--+0+-+-+ ---++-0++-- +++--+0--++ -+++--+0+++ +---++-0--- "
    "-+---+-+0-+ +-+++-+-0+- +-----++-0+ -+++++--+0- ++-+------0 --+-++++++0 00000000000",
}


def _dsd_2011(k: int) -> tuple[np.ndarray, dict]:
    """Return Jones and Nachtsheim's (2011) design of ``2k + 1`` runs for an odd ``k`` of 5 to 11, and its metadata."""
    level = {"+": 1.0, "-": -1.0, "0": 0.0}
    design = np.array([[level[c] for c in run] for run in _DSD_2011_ODD[k].split()])
    correlations = np.corrcoef(design, rowvar=False)
    largest = float(np.abs(correlations[np.triu_indices(k, 1)]).max())
    meta = {
        "construction": "jones_nachtsheim_2011",
        "conference_order": None,
        "fake_factors": 0,
        "note": (
            f"Jones and Nachtsheim's (2011) design of {2 * k + 1} runs for {k} factors, from their Figure 1: two runs "
            f"fewer than the conference-matrix design, but its main effects are correlated (|r| up to {largest:.3g}) "
            "and it has no fake factors to leave error degrees of freedom."
        ),
    }
    return design, meta


#: How a DSD takes two-level categorical factors (Jones and Nachtsheim 2013): ``"dsd"``, the
#: DSD-augment method, or ``"orth"``, the ORTH-augment method.
CATEGORICAL_METHODS = ("dsd", "orth")


def _dsd_centre_runs(n_categorical: int, categorical_method: str) -> int:
    """Return a DSD's center runs: one, two with categorical factors, four for ORTH-augment's two or more."""
    if categorical_method not in CATEGORICAL_METHODS:
        msg = f"categorical_method must be one of {CATEGORICAL_METHODS}; got {categorical_method!r}."
        raise ValueError(msg)
    if not n_categorical:
        return 1
    return 4 if categorical_method == "orth" and n_categorical > 1 else 2


def _dsd_order_for_budget(k: int, extra: int, budget: int | None, smallest_order: int = 0) -> int:
    """Conference order for ``k`` factors and ``extra`` center runs: the largest within ``budget``.

    Without a budget, the minimal order, or ``smallest_order`` when that is larger. Columns
    beyond ``k`` are fake factors (Jones and Nachtsheim 2017): they are not run as
    factors, but the foldover keeps them orthogonal to everything, so they give the
    analysis error degrees of freedom free of any second-order effect.
    """
    minimal = dsd_conference_order(k)
    if budget is None:
        return max(minimal, smallest_order)
    if budget < 2 * minimal + extra:
        smaller = (
            f" ({2 * k + 1} for Jones and Nachtsheim's 2011 design, whose main effects are correlated)"
            if extra == 1 and k in _DSD_2011_ODD
            else ""
        )
        raise ValueError(
            f"A definitive screening design for {k} factors needs at least {2 * minimal + extra} runs{smaller}; "
            f"budget={budget} is too small."
        )
    order = minimal
    while order + 2 <= MAX_ORDER and 2 * (order + 2) + extra <= budget:
        order += 2
    while conference_order_at_least(order) != order:  # step down to an order that can be built
        order -= 2
    return order


def dispatch_dsd(
    factors: list[Factor], budget: int | None = None, categorical_method: str = "dsd"
) -> tuple[np.ndarray, dict]:
    """Generate a Definitive Screening Design (DSD).

    The conference-matrix construction of Jones and Nachtsheim (2011), as given by
    Xiao, Lin and Bai (2012): with ``C`` a conference matrix of order ``m``
    (``C'C = (m - 1) I``), the design is ``[C; -C; 0]`` with ``2m + 1`` runs, and its
    first ``k`` columns are the factors. ``m`` is ``k`` for even ``k`` and ``k + 1`` for
    odd ``k``, stepped up where no conference matrix of that order can be built (see
    :func:`dsd_conference_order`). Main effects are then orthogonal to each other and
    to every quadratic and two-factor interaction column.

    Conference matrices come from :mod:`process_improve.experiments._finite_fields`:
    Paley's construction over GF(q) for every prime power ``q = m - 1`` (including 9,
    25, 27, 49) and the doubling of an antisymmetric matrix (orders 16, 40, 56, ...).
    Every matrix is checked against ``C'C = (m - 1) I`` before use; no approximate
    matrix is ever used.

    Two-level categorical factors use the DSD-augment method of Jones and Nachtsheim
    (2013): a categorical factor takes a conference-matrix column like any other, its
    two zeros (one in each half of the foldover) become ``+z`` and ``-z``, and the
    single center run becomes two, with the categorical factors at ``+b`` and ``-b``.
    The signs are chosen to maximize the determinant of the main-effects information
    matrix. Every main effect stays orthogonal to every second-order effect, and the
    continuous main effects stay orthogonal to each other. Resolving the zeros costs
    some orthogonality between a categorical main effect and the other main effects:
    it is slightly correlated with each continuous main effect (``|r|`` about 0.17 for
    four continuous factors and one categorical factor in 14 runs) and with the other
    categorical main effects.

    The ORTH-augment method (``categorical_method="orth"``, Jones and Nachtsheim 2013,
    Section 3) keeps every main effect orthogonal to every other instead, in the same
    runs for one categorical factor and two more runs for two to four. The price is
    that the main effects are no longer clear of the second-order effects: each is
    partly aliased with some quadratic effects and two-factor interactions (the
    paper's Table 5). A categorical factor's two zeros both become ``+1``, which leaves
    it orthogonal to the other columns of the foldover but adds 2 to its sum; center
    runs balance it. One categorical factor takes two center runs at ``-1``. Two to
    four take four, whose categorical settings are the columns of a 4 x 4 block with
    one ``+1`` in each column and each row, orthogonal to each other. More than four
    reuse the block's columns in turn, so a categorical factor is correlated only with
    those that share its column: ``2 n_B (c - 2 n_B - 2)`` nonzero off-diagonal entries
    of the main-effects information matrix for ``c`` categorical factors, ``n_B = c // 4``.

    Without a ``budget``, 3 or 4 factors take the conference matrix of order 6: 13 runs
    rather than the minimal 9, with 3 or 2 fake factors. The 9-run design cannot fit a full
    quadratic model in any 3 of its factors (10 coefficients); the 13-run design fits one in
    every 3 of them. ``budget=9`` gives the 9-run design, and the metadata's ``note`` says so.

    A ``budget`` larger than the minimal design adds fake factors: the conference
    matrix of the largest buildable order whose design fits the budget is used, and its
    extra columns are left out. Jones and Nachtsheim (2017) recommend this, because the
    unused columns give error degrees of freedom free of any second-order effect, which
    the analysis of a DSD (:func:`process_improve.experiments.analyze_omars`) needs.

    A ``budget`` of ``2k + 1`` or ``2k + 2`` runs for an odd ``k`` of 5, 7, 9 or 11 continuous
    factors, too small for the conference-matrix design, gives Jones and Nachtsheim's (2011)
    design of ``2k + 1`` runs instead (their Figure 1). It saves two runs; its main effects are
    still orthogonal to every second-order effect, but correlated with each other (``|r|`` up to
    0.25, 0.167, 0.125 and 0.3), and it has no fake factors, so the full second-order model leaves
    it no error degrees of freedom. The metadata's ``note`` says so.

    Parameters
    ----------
    factors : list[Factor]
        At least three factors: continuous, or categorical with exactly two levels.
    budget : int or None
        Largest number of runs. ``None`` gives the minimal design, or the 13-run design for 3
        or 4 factors.
    categorical_method : {"dsd", "orth"}
        How two-level categorical factors are added: DSD-augment (the default) or
        ORTH-augment.

    Returns
    -------
    tuple[np.ndarray, dict]
        Coded design matrix (categorical factors at -1 / +1) and metadata:
        ``construction``, ``conference_order``, ``fake_factors`` and, with categorical
        factors, ``n_categorical`` and ``categorical_method``. Without a ``budget``, when
        the order steps up (21, 22, 33, 34, 35 or 36 factors, say), a ``note`` says so and a
        ``UserWarning`` gives the same text.

    References
    ----------
    * Jones, B. and Nachtsheim, C. J. (2011).  "A class of three-level
      designs for definitive screening in the presence of second-order
      effects."  *Journal of Quality Technology*, 43(1):1-15.
    * Xiao, L., Lin, D. K. J. and Bai, F. (2012).  "Constructing
      definitive screening designs using conference matrices."  *Journal
      of Quality Technology*, 44(1):2-8.
    * Jones, B. and Nachtsheim, C. J. (2013).  "Definitive screening
      designs with added two-level categorical factors."  *Journal of Quality
      Technology*, 45(2):121-129.
    * Jones, B. and Nachtsheim, C. J. (2017).  "Effective design-based model
      selection for definitive screening designs."  *Technometrics*, 59(3):319-329.
    """
    return _conference_foldover(
        factors, budget, categorical_method, "definitive screening design", _DSD_SMALLEST_DEFAULT_ORDER
    )


def _conference_foldover(
    factors: list[Factor], budget: int | None, categorical_method: str, design_name: str, smallest_order: int = 0
) -> tuple[np.ndarray, dict]:
    """Return :func:`dispatch_dsd`'s design, called ``design_name`` in its note, as the minimal OMARS design is.

    Without a budget, the conference order is at least ``smallest_order``.
    """
    k = len(factors)
    categorical = [j for j, f in enumerate(factors) if f.type.value == "categorical"]
    for j in categorical:
        if len(factors[j].levels or []) != 2:
            raise ValueError(
                f"Factor {factors[j].name!r} has {len(factors[j].levels or [])} levels; definitive screening "
                "designs take two-level categorical factors only (Jones and Nachtsheim 2013). Use "
                'design_type="d_optimal" or "i_optimal" for a factor with more levels.'
            )
    extra = _dsd_centre_runs(len(categorical), categorical_method)
    if budget is not None and not categorical and k in _DSD_2011_ODD and 2 * k + 1 <= budget < dsd_run_count(k):
        return _dsd_2011(k)
    m = _dsd_order_for_budget(k, extra, budget, smallest_order)
    conference, construction = conference_matrix(m)
    folded = np.vstack([conference, -conference]).astype(float)[:, :k]
    meta: dict = {"construction": construction, "conference_order": m, "fake_factors": m - k}
    usual = k + k % 2
    if budget is None and m == smallest_order > usual:
        minimal = 2 * usual + extra
        meta["note"] = (
            f"The {design_name} for {k} factors has {2 * m + extra} runs rather than the minimal {minimal}, with "
            f"{m - k} fake factors, so that a full quadratic model fits in every 3 of the factors. budget={minimal} "
            f"gives the {minimal}-run design."
        )
    elif budget is None and m > usual:
        meta["note"] = (
            f"No conference matrix of order {usual} can be built here, so the {design_name} for {k} "
            f"factors uses the next order that can, {m}: {2 * m + extra} runs rather than {2 * usual + extra}, with "
            f"{m - k} fake factors (columns left out of the design)."
        )
        warnings.warn(meta["note"], category=UserWarning, stacklevel=user_stacklevel())
    if not categorical:
        return np.vstack([folded, np.zeros((1, k))]), meta
    meta["n_categorical"], meta["categorical_method"] = len(categorical), categorical_method
    augment = _orth_augment if categorical_method == "orth" else _dsd_augment
    return augment(folded, categorical), meta


#: Up to this many categorical factors, every sign choice of the DSD-augment method is tried.
_MAX_EXHAUSTIVE_CATEGORICAL = 7


def _dsd_augment(folded: np.ndarray, categorical: list[int]) -> np.ndarray:
    """Jones and Nachtsheim's (2013) DSD-augment: resolve the categorical columns' zeros and add two center runs."""
    n_half, k = folded.shape[0] // 2, folded.shape[1]
    zero_rows = [int(np.flatnonzero(folded[:n_half, j] == 0)[0]) for j in categorical]
    c = len(categorical)
    if c <= _MAX_EXHAUSTIVE_CATEGORICAL:
        candidates = (np.array(signs) for signs in itertools.product((-1.0, 1.0), repeat=2 * c))
    else:  # one-at-a-time flips of an alternating pattern, linear in c (the paper uses an exchange here)
        seed = np.where(np.arange(2 * c) % 2 == 0, 1.0, -1.0)
        candidates = (seed * np.where(np.arange(2 * c) == i, -1.0, 1.0) for i in range(-1, 2 * c))
    best, best_value = folded, -np.inf
    for signs in candidates:
        design = np.vstack([folded, np.zeros((2, k))])
        for position, (j, row) in enumerate(zip(categorical, zero_rows, strict=True)):
            design[row, j], design[row + n_half, j] = signs[position], -signs[position]
            design[-2, j], design[-1, j] = signs[c + position], -signs[c + position]
        model = np.column_stack([np.ones(len(design)), design])
        value = float(np.linalg.slogdet(model.T @ model)[1])
        if value > best_value + 1e-12:
            best, best_value = design, value
    return best


#: The categorical settings of ORTH-augment's four center runs, a column per categorical factor
#: in turn: each column sums to -2 and the columns are orthogonal.
_ORTH_CENTRE_BLOCK = np.array([[-1, -1, -1, 1], [-1, -1, 1, -1], [-1, 1, -1, -1], [1, -1, -1, -1]], dtype=float)


def _orth_augment(folded: np.ndarray, categorical: list[int]) -> np.ndarray:
    """Jones and Nachtsheim's (2013) ORTH-augment: categorical zeros set to +1, and center runs to balance them."""
    n_half, k = folded.shape[0] // 2, folded.shape[1]
    design = folded.copy()
    for j in categorical:
        row = int(np.flatnonzero(folded[:n_half, j] == 0)[0])
        design[row, j] = design[row + n_half, j] = 1.0  # the same sign in both halves: orthogonal to the rest
    centre = np.zeros((2 if len(categorical) == 1 else 4, k))
    for i, j in enumerate(categorical):
        centre[:, j] = -1.0 if len(categorical) == 1 else _ORTH_CENTRE_BLOCK[:, i % 4]
    return np.vstack([design, centre])
