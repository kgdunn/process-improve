The Next Round of an Experiment
===============================

A study is a sequence of rounds, and after every round the question is the same: given every
run so far, what should the next round be? ``recommend_next_step`` answers it with one action,
the reasons with their numbers, the runs to make in the factors' own units, and what to do with
them once they are made. Called after every round, it carries a study from its first screening
design to a confirmed optimum.

It plans nothing in advance: ``recommend_strategy`` plans the stages before the first run, and
``recommend_next_step`` decides each next one from the results. The decision is deterministic:
the same runs always give the same answer.

A worked example
----------------

Eight factors are screened with a definitive screening design, and the process (unknown to the
experimenter) has three active main effects and one interaction:

.. code-block:: python

    from process_improve.experiments import Factor, TrueProcess, generate_design, recommend_next_step

    names = list("ABCDEFGH")
    factors = [Factor(name=n, low=-1, high=1) for n in names]
    runs = generate_design(factors, design_type="dsd", n_center_points=5).design_actual[names]
    truth = TrueProcess({"Intercept": 100, "A": 10, "C": 7, "G": -6, "A:C": 8}, sigma=3)
    runs["y"] = truth.simulate(runs, random_state=1).to_numpy()

    step = recommend_next_step(factors, runs, "y", ranges_can_move=False)
    print(step["action"], step["evidence"]["active_terms"])
    # confirm ['A', 'C', 'G', 'A:C']

The staged analysis of the design finds exactly the active terms, the best settings sit at
three edges of the ranges, and the ranges cannot move, so the next round is three confirmation
runs there. ``step["runs"]`` holds them, ``step["after"]`` says how to judge them, and
``step["evidence"]["optimum"]`` gives the prediction with the interval their mean should fall
in. Made and passed back as ``confirmation_runs``, runs whose mean falls inside it stop the
study.

With ``ranges_can_move=True`` the same runs give ``move_region`` instead: the slope at the
edges is many times the noise, so four runs along the path of steepest ascent come first.
How surely the runs fix that path's direction is the half-angle of its confidence cone:
:func:`~process_improve.experiments.steepest_ascent_cone` gives it, with the fraction of all
directions that the runs cannot rule out.

The loop
--------

After every round, append the new runs to ``runs`` and call again, passing ``history``, the
actions so far. Some actions ask for more:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Action
     - What to do with its runs
   * - ``confirm``
     - Make them, and pass them as ``confirmation_runs``, not in ``runs``. After a miss the
       reply may ask for the confirmation again: add the runs that missed to ``runs``, and
       pass only the new ones as ``confirmation_runs``.
   * - ``add_center_points``, ``replicate``, ``de_alias``, ``augment_to_rsm``,
       ``add_runs_for_model``, ``add_runs_by_expected_improvement``
     - Make them and append them to ``runs``.
   * - ``widen_ranges``
     - Set each factor's range to ``new_ranges`` and start the runs afresh with the ones given.
   * - ``move_region``
     - Make the runs in order and stop at the first that does worse than the one before. Center
       new ranges, as wide as these, on the best run, and start a new design there.
   * - ``stop``, ``investigate``
     - The study ends, or waits for a look at the process.

Runs made in rounds
~~~~~~~~~~~~~~~~~~~

A process can drift between rounds: a new lot of raw material, a recalibrated instrument. Pass
the column that holds each run's round as ``block``, and every model fits a shift for each
round, so the drift neither biases the effects nor swells the noise. In a simulated study whose
second round ran 8 units (11 noise standard deviations) high, the blocks recovered the true
optimum; without them the noise estimate grew more than fourfold and the effects of A and B were
lost. The next runs are predicted as the process was in the latest round, since that is when
they are made. Center runs made in a round with no corner runs cannot show curvature: they differ
from the corners by that round's shift as well, so curvature is not judged and the step's reasons
say so. Make center runs in the same round as corner runs to test it.

.. _next-step-hard-limits:

Ranges that are limits of the process
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ranges_can_move=False`` holds every range. To hold only some, mark those factors with
``Factor(..., hard_limits=True)``. The path of steepest ascent then moves only the other
factors, with each held factor kept at its best end. When nothing stands out, only the other
ranges are widened, and the runs are made again when every range is held. Each step's reasons
say which factors the response would improve past their limits, which tells the experimenter
what the limits cost.

The rules, in order
-------------------

1. **Confirmation runs** are judged by their mean against the prediction interval for a mean of
   that many runs, the interval that the ``confirm`` step gave. It is worked from the model for
   prediction, with that model's degrees of freedom for error. The terms of that model were
   chosen on the same runs, which the interval does not allow for, so it holds the mean less
   often than its confidence says: at a stated 95%, in 81% to 93% of simulated two-level
   studies of 8 to 32 runs with two real effects and three confirmation runs, and least often
   in the smallest design with effects near the noise. The step says so beside the interval.
   Inside it, the study stops, unless the goal still improves past an edge of a
   range that may move. A miss first gets the runs that show what the design could not (axial
   runs, a fold-over); else, when the model chosen again with the missed runs among its data
   has its optimum elsewhere, that optimum is confirmed; else a miss that may be chance is
   confirmed again and judged on the new runs alone, since pooling them with the runs that
   missed would carry the first miss into the second test. A gross miss (more than three
   half-widths of the interval), or a second one, is ``investigate``. After a second miss,
   when the full quadratic model misses the runs as well, the runs of rule 8 are offered as
   the alternative: if the process has not changed, no polynomial describes the response.
   They are not chosen, as the repeats of the missed runs give the pure error that the lack
   of fit is judged against, and a shift of the process would make the quadratic miss too.
2. A model with fewer than two **degrees of freedom for error** cannot be judged: center runs
   for a two-level design, else the runs made again.
3. **Nothing stands out** from the noise. With fewer than four degrees of freedom for error, a
   real effect can fail to stand out for want of them, so runs are added first. Otherwise the
   ranges are widened by half again (or the runs made again, when the ranges cannot move); if
   that was done before, the study stops: no factor moves the response by more than the noise.
4. An active term is **aliased with a plausible interaction**, one whose two factors are both
   active (strong heredity), so the runs cannot say which is real: fold the design over, or add
   runs chosen for the model that holds both. An interaction counts as aliased when the model's
   columns reproduce its column with an R squared of 0.9 or more: wholly in a regular fraction,
   and not in a Plackett-Burman or definitive screening design, whose partial aliasing the
   analysis separates.
5. **Curvature** the runs cannot model: axial runs, which make a face-centered central composite
   design and keep every run inside the ranges, or runs chosen for the full quadratic model.
   The curvature center runs show could be any factor's square, and near an optimum a factor's
   linear effect vanishes while its square does not, so the axial runs go in every numeric
   factor, up to six, rather than in the active ones only. With more factors, the full quadratic
   model goes in the active factors, and runs chosen (D-optimal) tell the other factors' squares
   apart. The same holds for a square judged active whose column the runs share with other
   squares: the analysis names only the first of them, so the runs that follow separate them all
   before the optimum is sought.
6. A **lack of fit** that the full quadratic model in the active factors does not remove: the
   model misses effects, and they went into its residual. Every factor with some evidence of an
   effect (a term with a p-value below 0.2) joins the active ones, and runs are chosen for the
   full quadratic model in all of them. Confirmation runs at an optimum the model cannot be
   trusted to find would test little. When no factor shows such evidence, or the runs already
   fit that model, the effects missed are likeliest to be interactions of an active factor with
   another (see below), and runs are chosen (D-optimal) to test those the runs so far cannot.
   The lack of fit counts when the model the terms were judged in shows it, even when the final
   model's own test does not: the final model holds only some of those terms, so it misses the
   repeats too, and its own test has less power.
7. The best settings sit at an **edge**, and the goal improves past it by more than twice the
   noise per coded unit: when the ranges may move, four runs along the path of steepest ascent.
8. A **lack of fit that remains** in the full quadratic model in every factor with some evidence
   of an effect, though the runs fit that model: no polynomial describes the response over the
   ranges. Three runs go where a Gaussian process of every run expects the most improvement on
   the best so far, inside the ranges
   (:func:`~process_improve.experiments.suggest_next_runs`); the results of earlier blocks are
   first shifted to the latest. Once it expects less than 1% of the range of the results more,
   the study stops at the run it rates best: confirmation runs are judged against the
   polynomial, which does not fit. The edge rule comes first, as the Gaussian process cannot
   look past the ranges.
9. Otherwise, **confirm** at the predicted optimum.

How the terms are judged
------------------------

Testing the terms a stepwise search picked, on the data that picked them, makes them look
stronger than they are. Each term is therefore tested in the largest model the runs can test it
in:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Runs
     - Judged by
   * - Enough runs for the full quadratic, the interactions or the main-effects model, with two
       degrees of freedom left for error
     - t-tests in the largest of these, with one column per chain of exactly aliased terms
   * - A saturated two-level design (a fraction, or a full factorial without repeats)
     - Lenth's method on all its contrasts, with simulated critical values
   * - A two-level design whose center runs leave the t-tests fewer than four degrees of
       freedom for error (a 16-run fraction with three center runs leaves two)
     - Lenth's method on the contrasts of the two-level runs, worth about a third as many degrees
       of freedom as contrasts, and a curvature test of the center runs against their repeats;
       for the signal, each at ``alpha / 2``
   * - A definitive screening design
     - its staged analysis (``analyze_omars``), every test at ``alpha``, with strong heredity
       for interactions
   * - A Plackett-Burman design, or second-order terms partly aliased with each other
     - t-tests of every main effect and of the second-order terms a stepwise search (AICc)
       proposes, since main effects alone would leave an active interaction in the error, where
       it hides them. A square may enter the search without its main effect: a factor whose best
       setting is in the middle of its range has a square and no main effect.

The last row is the one place where the terms tested are the terms a search chose, and its
p-values overstate the evidence when the search weighs many candidates. On pure noise, a false
square or interaction passed its t-test in 87% of simulated 48-run studies of 12 factors (78
candidates), but in 5% of 15-run Plackett-Burman studies of 8 factors, where the small-sample
penalty of AICc keeps the search short. This is kept on purpose: confirmation runs catch a false
term at the cost of a few runs. P-values simulated to allow for the search cut the false alarms
to 3%, but they also missed weak real terms. Followed round by round on known processes, they
saved runs on a 12-factor study and fell further short of the optimum on a 10-factor study with
weak curvature (0.90 noise standard deviations against 0.72, on average).

When something stands out but the model judged does not fit the repeated runs (its
lack-of-fit test is significant at ``alpha``), its residual holds the effects it leaves out and
overstates the noise: every term looks smaller than it is. The terms are then tested against
the repeats' own variation (pure error) instead, when that has four degrees of freedom or more.
With fewer, the test finds a lack of fit most often when the repeats happen to agree closely,
and so many terms would look active by chance. After a missed confirmation the missed runs are
themselves repeats, far from the model; the rules for a miss handle them, and the terms are not
judged against them.

Interactions of the active factors that this could not test are then tested in the model of the
active terms. When the model judged does not fit the repeats, the interactions of an active
factor with every other factor are tested too (weak heredity), with Holm's method across them.
An effect that changes sign across an active factor's range averages out of the other factor's
main effect, so the main effects give no pointer to it. Lenth's own margins, a t quantile on a third as many degrees of freedom as
contrasts, are approximate: with seven contrasts the individual one is 3.76 pseudo standard
errors where the exact value is 2.30 (Ye and Hamada, 2000), and the simultaneous one is so wide
that two clear effects in an eight-run design rarely pass it. ``recommend_next_step`` uses
critical values simulated for the number of contrasts.

Whether anything stands out at all is one test at ``alpha``. The smallest p-value times the
number of terms (Bonferroni) sees one large effect; the F-test of the whole model sees several
moderate ones, which Bonferroni misses with few degrees of freedom for error. The statistic is
the smaller of the two, and its critical value is simulated for the design, so pure noise raises
a false alarm in one study in twenty.

How well it works
-----------------

Each study below was simulated 40 times on a known process with normal noise, following every
recommendation from the first design until the study stopped. The shortfall is how far the true
response at the final settings falls below the true optimum (inside the ranges when they cannot
move), in noise standard deviations.

.. list-table::
   :header-rows: 1
   :widths: 34 34 10 11 11

   * - Study
     - Path taken most often
     - Runs
     - Shortfall
     - Worst
   * - Adhesion (8 factors, three active, one interaction), DSD
     - confirm, stop
     - 25.1
     - 0.00
     - 0.06
   * - Adhesion, Plackett-Burman with three center runs
     - confirm, stop
     - 19.6
     - 0.00
     - 0.00
   * - Adhesion, Plackett-Burman without center runs
     - confirm, stop
     - 18.8
     - 0.00
     - 0.00
   * - Adhesion, 2\ :sup:`8-4` with three center runs
     - confirm, stop
     - 24.8
     - 0.00
     - 0.00
   * - Interior maximum, 2\ :sup:`3` with three center runs
     - augment_to_rsm, confirm, stop
     - 23.2
     - 0.01
     - 0.04
   * - Interior minimum, 2\ :sup:`4-1` with three center runs
     - augment_to_rsm, confirm, stop
     - 24.4
     - 0.17
     - 0.68
   * - Curvature in one of eight factors, 2\ :sup:`8-4` with three center runs
     - augment_to_rsm, confirm, stop
     - 32.6
     - 0.01
     - 0.04
   * - Interior maximum, six-factor DSD
     - confirm, stop
     - 21.1
     - 0.15
     - 1.2
   * - Resolution III fraction, an active effect aliased with A:B
     - de_alias, confirm, stop
     - 19.6
     - 0.00
     - 0.00
   * - Optimum outside the ranges, 2\ :sup:`3` with three center runs
     - augment_to_rsm, move_region, augment_to_rsm, confirm, stop
     - 47.4
     - 0.04
     - 0.37
   * - Pure noise, 2\ :sup:`4` with three center runs
     - widen_ranges, stop
     - 38.2
     - 0.00
     - 0.00

Of the 440 studies, 437 stopped and three ended with ``investigate`` when their confirmation
runs missed the prediction, each at settings within 0.04 noise standard deviations of the optimum. The
largest shortfalls come from a square missed at the 0.05 level in a design with few degrees of
freedom for error: the confirmation runs then agree with a model whose optimum sits at an edge
rather than just inside it.

A design that moves with the study
----------------------------------

A Doehlert design fits the quadratic model in ``k^2 + k`` runs on a shell around its center,
plus center runs: for two factors, a hexagon and its center. Two of its properties suit a study
made in rounds. Centered on one of its own runs, the new design holds ``2k`` runs of the first,
so a move towards an optimum costs ``k^2 - k + 1`` new shell runs and ``n_center_points - 1`` new center runs.
With one more factor, held at the middle of its range while the first runs were made, every run is
kept and ``2(k + 1)`` are added. ``metadata["already_made"]`` marks the runs of the design just
before, which need not be made again:

.. code-block:: python

    from process_improve.experiments import Factor, add_doehlert_factor, move_doehlert

    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    moved = move_doehlert(factors, onto={"T": 140, "P": 2}, n_center_points=1)
    print(moved.n_runs, sum(moved.metadata["already_made"]))  # 7 4
    wider = add_doehlert_factor(factors, Factor(name="t", low=10, high=30), n_center_points=1)
    print(wider.n_runs, wider.n_runs - sum(wider.metadata["already_made"]))  # 13 6

``metadata["factors"]`` holds the factors of the design just made, with their moved ranges, so the
next move, or the next factor, starts from it. ``metadata["runs_made"]`` holds every run made once
that design is run. Given to the next move as ``runs_made``, it marks a run of any earlier design,
so a move back onto the first design finds all seven of its runs, where the design just before
holds four. A first move takes the design moved to have made as many center runs as the new
design; if it made another number, give its ``design_actual`` as ``runs_made``.
``add_doehlert_factor`` takes ``runs_made`` too. It carries every earlier run into the design with
the new factor, held at the middle of its range, so a move after the factor is added still finds
the runs of the first design.

When the new design has more center runs than the earlier one made, ``earlier_center_points`` says
how many were made, and the rest are new runs. It is given without ``runs_made``, which already
lists the center runs made:

.. code-block:: python

    again = move_doehlert(moved.metadata["factors"], onto={"T": 160, "P": 2}, n_center_points=1)
    print(again.design_actual["T"].min(), again.design_actual["T"].max())  # 140.0 180.0
    back = move_doehlert(
        moved.metadata["factors"], onto={"T": 120, "P": 2}, n_center_points=1, runs_made=moved.metadata["runs_made"]
    )
    print(back.n_runs, sum(back.metadata["already_made"]))  # 7 7
    wider = add_doehlert_factor(
        again.metadata["factors"], Factor(name="t", low=10, high=30), n_center_points=3, earlier_center_points=1
    )
    print(wider.n_runs, wider.n_runs - sum(wider.metadata["already_made"]))  # 15 8

Each column of the shell is stretched to its factor's range, so every factor reaches its low and
its high. The factors do not have the same number of levels: the first has 5, the last 3 and
those between 7, so list last the factor that is hardest to set. The design is neither rotatable
nor orthogonal; ``compare_designs`` sets it beside a central composite or a Box-Behnken design.
With one center run it has as many runs as a Box-Behnken design for three factors, and fewer for
four (Doehlert, 1970).

References
----------

- Doehlert, D. H. (1970). Uniform shell designs. *Applied Statistics*, 19(3), 231-239.
- Ye, K. Q. and Hamada, M. (2000). Critical values of the Lenth method for unreplicated factorial
  designs. *Journal of Quality Technology*, 32(1), 57-66.
