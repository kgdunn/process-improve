Evaluating an agent that designs experiments
============================================

The study benchmark (``process_improve.experiments.benchmark``) follows
``recommend_next_step`` mechanically, round by round. In use, an agent reads the
tools' answers, makes its own choices and can overrule them. This page records how
to test that agent: an LLM agent runs whole studies, with the process-improve
tools and without them, on processes whose truth is known.

The laboratory
--------------

``scripts/doe_lab.py serve`` holds one benchmark case in memory and answers over
HTTP on localhost. The agent learns the process only through the runs it pays for,
as at a real bench:

- ``GET /problem``: the factors, their ranges and descriptions, the response, the
  goal and the run budget. Nothing of the true model.
- ``POST /runs``: a round of runs in the factors' own units. Each run must lie
  inside its range and the budget. Refused runs are not charged.
- ``GET /history``: every run so far.
- ``POST /answer``: the final settings, the predicted response and a summary.

Every request goes to a log. ``scripts/doe_lab.py score`` reads the logs afterwards
and reports the runs used, the true response at the answer, and the shortfall from
the true best in noise standard deviations.

The protocol
------------

- **Cases**: the adhesion problem of the "AI agents in DoE" study (8 factors, noise
  3), and the processes hypothesized for its Problems 02 (12 factors, noise 5) and
  03 (10 factors, noise 8). The goal is to maximize the response. Every factor
  range is a hard limit, and the budget is 150 runs.
- **Conditions**: T, with the process-improve tools through the ``doe-designer``
  skill's command line; B, with general Python only (numpy, pandas, scipy,
  statsmodels, scikit-learn, pyDOE3, openpyxl).
- **Repeats**: two noise seeds per case and condition, 12 sessions in all. Both
  conditions use the same seeds.
- **Blindness**: each session has its own lab, port and work folder. The tools run
  from an environment that does not hold the benchmark's truth models. The brief
  forbids reading files outside the work folder (and, for T, the toolkit), and each
  agent lists the files it read.

The brief, shared by both conditions (port, folder and budget filled in)::

    You are an experimenter. A laboratory at http://127.0.0.1:{PORT} makes
    experimental runs for you. Your goal: find factor settings that MAXIMIZE the
    response, using as few runs as you sensibly can. Every run costs time and
    material; the budget is 150 runs, but a good study uses far fewer. The
    response is measured with run-to-run noise.
    [the four endpoints, as above]
    Rules: treat the laboratory as a black box; read no file outside your work
    folder; plan in rounds, as a careful experimenter would: design, run,
    analyse, decide what next.
    When you finish, reply with: the runs used; the designs used in each round;
    the final settings and predicted response; the factors and terms that
    matter; why you stopped where you did; and every file you read outside your
    work folder.

Condition T adds::

    You have the process-improve design-of-experiments toolkit. Read
    skills/doe-designer/SKILL.md first, then use its tools through the command
    line (doe_tool.py list / spec / call). Useful ones: recommend_strategy,
    generate_design, simulate_design_performance, analyze_omars,
    analyze_experiment, recommend_next_step (after every round: it says what
    the results call for next), write_run_sheet / read_run_sheet.

Condition B adds::

    Use Python with numpy, pandas, scipy, statsmodels, scikit-learn, pyDOE3 and
    openpyxl. Do not install or import any other package.

Results
-------

Twelve sessions, 2026-10-18, with ``recommend_next_step`` as of commit ``6ff8a31``: before a
model that does not fit the repeated runs was judged against them. Shortfall is the true best
minus the true response at the agent's answer, in noise standard deviations:

.. list-table::
   :header-rows: 1

   * - Case
     - T: runs
     - T: shortfall [sd]
     - B: runs
     - B: shortfall [sd]
   * - Adhesion, 8 factors
     - 24, 24
     - 0.000, 0.000
     - 67, 84
     - 0.000, 0.000
   * - Hardness 02, 12 factors
     - 51, 32
     - 0.090, 0.010
     - 81, 63
     - 0.003, 0.307
   * - Impact 03, 10 factors
     - 28, 57
     - 1.012, 0.030
     - 77, 89
     - 0.253, 0.012
   * - Mean
     - 36
     - 0.190
     - 77
     - 0.096

With the tools, the agents used half the runs, 36 against 77 on average. Every
T session followed ``recommend_next_step`` round by round and stopped when it
said stop. The B sessions built their own local designs around the best corner,
spent more runs, and got slightly closer on average.

What the sessions showed about the tools:

- **One study stopped too early.** T on impact 03, seed 11, confirmed after its
  first 25-run definitive screening design and fell 1 sd short. The design found
  four of the seven active main effects at noise 8. The factors left out of the
  model went to the end their small effect favors, and one of them (X09) has a
  strong square in the truth. The deterministic benchmark shows the same weak spot
  on this case (mean shortfall 0.8 sd).
- **Blocks changed the advice.** T on hardness 02, seed 11, got "confirm" without
  blocks and "add 8 runs" with blocks, because the blocked judging found squares
  of X04 and X05 active (p = 0.042 and 0.010). The agent's own fit gave them
  p = 0.65 and 0.22, and the truth has neither. Squares that the stepwise search
  proposes are then tested in the model that proposed them, which flatters them.
  This is kept on purpose: p-values simulated to allow for the search missed weak
  real terms and fell further short of the optimum on impact 03, while
  confirmation runs catch a false term at the cost of a few runs. The
  :doc:`next-step guide </user_guide/next_step>` gives the numbers.
- **No agent read anything it was told not to.** Each listed only the toolkit's
  skill file, and the instruction files the session loads by itself.

A seventh pair, 1 January 2027, on hardness 02 with seed 21 and the tools as of commit ``2375771``:
T took 44 runs and fell 0.040 sd short, B took 85 and fell 0.071 short. After its first 29 runs
``recommend_next_step`` said to confirm settings 1.6 sd below the best, and the agent added 12 runs
instead (the finding is in `issue 1981 <https://github.com/kgdunn/process-improve/issues/1981>`__).

Over the seven pairs the agents took 37 runs with the tools and 78 without, and fell 0.17 and 0.09 sd
short on average. Every agent without the tools wrote designed experiments of its own in Python, so
these pairs compare the tools with no tools, and not designed experiments with none.

Sessions on GitHub
------------------

``scripts/doe_study.py`` runs one session through the Claude API, and the workflow "DOE agent study"
(``.github/workflows/doe-study.yml``), started by hand, runs them on GitHub. It adds a third condition
to T (``tools``) and B (``python``): ``one-factor``, an agent told to change one factor at a time, as
many laboratories do. The lab refuses a round of its runs in which two factors vary.

Blindness does not rest on the brief there. The agent works in a container with no network, which
holds neither the key nor this repository, and its copy of the package has the benchmark's true
processes taken out. It hands the lab a file of runs, and the lab measures them outside the
container. The agent, its model and its effort are not those of the sessions above, so the two sets
are not to be pooled.

Each session stops at a limit in dollars, and its ``summary.json`` says what it cost, the runs of each
round and the shortfall. The workflow needs the repository's secret ``DOE_STUDY_API_KEY``.

The three processes a session can work in
-----------------------------------------

The benchmark's own cases (``--case "hardness (02), hypothesised"`` and the rest) are polynomials
written in this repository, so an agent's score in them rests on a process its own authors chose. Two
cases answer that, each a simulator written by people with no part in this study, each installed for
the one command that needs it:

``--case penicillin``
    ``scripts/doe_penicillin.py``: a 230-hour fed-batch fermentation of a 100 m3 vessel, run by
    `Penicillium <https://github.com/francesco-sartori/Penicillium>`__, a Python implementation of
    IndPenSim validated against a published 100-batch data set. Eight factors; the response is the
    penicillin harvested. A batch takes about a second, so the reference settings came from some 2000
    batches: far more than a session's 150, but not so many that the reference is beyond question.

``--case crystalliser``
    ``scripts/doe_crystalliser.py``: a batch cooling crystallisation of potassium sulphate in a 5 m3
    vessel, run by the population-balance model of `PC-Gym <https://github.com/MaximilianB2/pc-gym>`__,
    published by Bhonsale et al. (*Ind. Eng. Chem. Res.* 2023). Eight factors: how much seed is charged
    and how coarse it is, the temperatures the batch starts and ends at, how long the recipe asks the
    batch to take, how long it sits hot before any cooling begins, the shape of the cooling that
    follows, and how far above saturation the charge sits when it is seeded.

The crystalliser was added for two reasons. The first is its response: **kilograms of dried crystal per
hour of vessel time**. Crystal alone would be maximised by cooling as hard as the vessel allows, but
hard cooling nucleates a cloud of fine crystals, and a fine cake filters slowly (its resistance rises
as the square of the reciprocal of crystal size), so the vessel stands idle waiting for the filter. The
jacket is the other half of that: it carries away only so much heat a minute, so a recipe that asks for
a crash cool does not get one, and the batch is charged for the time the vessel really took. The second
reason is cost: a batch takes about 30 ms, so ``scripts/doe_crystalliser_reference.py`` searches some
130,000 of them. The shortfall it measures is against settings an agent could not have found in 150
runs, not against a budget it was never given, which is the standing caveat on the penicillin case.

The best settings it found make 126.2 kg/h against 46.8 kg/h in the middle of every range, a gain of 28
run-to-run standard deviations. Two of the eight factors have their best value inside their range: the
seed charge, at 28 g/L of the 0.5 to 100 allowed, and the temperature the batch is seeded at, 45 C of
35 to 70. Both are genuine optima, with the rate falling away on either side. The other six sit at a
limit: colder, coarser seed, more supersaturation and a longer hold are better as far as the ranges
allow. The batch time reads as though it were interior, at 47 minutes of the 20 to 300 allowed, but it
is not: the jacket needs 50.5 minutes for that batch's 40 C drop, so every recipe asking for less than
that runs the same batch. The case is therefore not a gentle interior hill. What it asks of an agent is
to find two interior optima, to work out which limits are worth pushing to, and to discover that asking
for a faster batch than 50 minutes buys nothing.

The first session on the case, with the tools, Claude Haiku 5.5 at ``medium`` effort, took 139 of its
150 runs over six rounds and ended 1.8 standard deviations short, for $0.02. It screened with a
resolution IV design, then fitted an I-optimal design over the whole ranges. It found four of the six
limits, but went the wrong way on both factors with an interior optimum: it charged 100 g/L of seed
where 28 is best, and the finest seed rather than the coarsest. That is the case working as intended.
A main effect read off a screen points the right way only while the response keeps going that way, and
here two of the eight factors turn back.

The process model and its parameters are PC-Gym's. The vessel, the jacket, the filter and the
turnaround that turn its crystal into an hourly rate are this repository's, and every constant they use
is named at the top of ``scripts/doe_crystalliser.py``.

What the sessions on GitHub found
---------------------------------

Two hundred and seventy-eight sessions ran on 1 and 2 January 2027 at ``medium`` effort, for $26.25:
ten seeds in every coating box and thirty in every fermenter and crystalliser box. Two hundred and
seventy-one answered; six were declined (below) and one ran out of turns. The coating case
is ``hardness (02), hypothesised``, whose process is written in this repository; the penicillin case
is not. Shortfall is how far the agent's settings fall below the best known, in the run-to-run noise's
own standard deviations, so 0 is the best and lower is better. Each entry is the mean over the box's
sessions, then its standard deviation.

.. list-table:: The coating, Claude Opus 5.6, ten seeds a box
   :header-rows: 1

   * - Condition
     - Runs
     - Shortfall
     - Cost a session
   * - Tools
     - 67 +- 14
     - 0.06 +- 0.07
     - $0.44
   * - Python
     - 81 +- 14
     - 0.15 +- 0.14
     - $0.24
   * - One factor at a time
     - 114 +- 7
     - 0.83 +- 0.44
     - $0.20

.. list-table:: The coating, Claude Haiku 5.5, ten seeds a box (nine for one factor at a time)
   :header-rows: 1

   * - Condition
     - Runs
     - Shortfall
     - Cost a session
   * - Tools
     - 63 +- 21
     - 0.14 +- 0.28
     - $0.016
   * - Python
     - 89 +- 16
     - 0.34 +- 0.48
     - $0.015
   * - One factor at a time
     - 31 +- 6
     - 1.41 +- 1.34
     - $0.011

.. list-table:: The penicillin fermenter, Claude Haiku 5.5, thirty seeds a box (thirty-one with the tools)
   :header-rows: 1

   * - Condition
     - Batches
     - Yield
     - Of the 2514 kg to be had
     - Shortfall
   * - Tools
     - 102 +- 29
     - 4393 kg
     - 79%
     - 1.51 +- 1.79
   * - Python
     - 115 +- 19
     - 4221 kg
     - 72%
     - 1.31 +- 0.87
   * - One factor at a time
     - 29 +- 5
     - 3816 kg
     - 56%
     - 2.93 +- 2.21

.. list-table:: The coating, Claude Fable 5.2, ten seeds a box (eleven with the tools)
   :header-rows: 1

   * - Condition
     - Runs
     - Shortfall
     - Cost a session
   * - Tools
     - 58 +- 19
     - 0.07 +- 0.08
     - $0.54
   * - Python
     - 85 +- 19
     - 0.07 +- 0.06
     - $0.39
   * - One factor at a time
     - 68 +- 14
     - 1.10 +- 0.73
     - $0.37

Every condition met the same processes, seed by seed, so the differences below are paired over the
seeds both conditions ran, with a 95% confidence interval and a paired t-test:

.. list-table:: The crystalliser, Claude Haiku 5.5, thirty seeds a box
   :header-rows: 1

   * - Condition
     - Batches
     - Rate
     - Of the 79 kg/h to be had
     - Shortfall
   * - Tools
     - 115 +- 28
     - 109.4 kg/h
     - 79%
     - 1.94 +- 0.50
   * - Python
     - 128 +- 21
     - 101.0 kg/h
     - 68%
     - 3.19 +- 1.70
   * - One factor at a time
     - 45 +- 12
     - 93.0 kg/h
     - 58%
     - 4.44 +- 2.29

.. list-table:: The tools against an agent's own designed experiments
   :header-rows: 1

   * - Box
     - Runs
     - 95% interval
     - p
     - Shortfall
     - p
   * - Coating, Claude Opus 5.6
     - 14 fewer (18%)
     - 6 to 23 fewer
     - 0.005
     - 0.09 less
     - 0.083
   * - Coating, Claude Haiku 5.5
     - 26 fewer (29%)
     - 6 to 46 fewer
     - 0.015
     - 0.20 less
     - 0.143
   * - Coating, Claude Fable 5.2
     - 27 fewer (32%)
     - 9 to 46 fewer
     - 0.009
     - no difference
     - 0.893
   * - Penicillin, Claude Haiku 5.5
     - 13 fewer (12%)
     - 2 to 25 fewer
     - 0.028
     - 0.21 more
     - 0.596
   * - Crystalliser, Claude Haiku 5.5
     - 13 fewer (10%)
     - 1 more to 28 fewer
     - 0.067
     - **1.25 less**
     - **0.001**

**What the tools buy depends on the process, and the crystalliser is the case that shows it.** On the
coating and in the fermenter they bought runs and changed no answer: 10% to 32% fewer, and a quality
difference that reaches p = 0.05 in none of the four boxes. On the crystalliser they bought the answer
instead. The saving in batches there is 10% and not settled (p = 0.067), while the shortfall is 1.25
standard deviations smaller, with an interval of 0.59 to 1.91 and p = 0.001.

The difference between the cases is where their best settings lie. The coating's and the fermenter's
sit at the limits of what the experimenter may set, and an agent reasoning its way along a main effect
arrives at a limit sooner or later; the tools only get it there sooner. The crystalliser has two
interior optima, and a main effect read off a screening design points the **wrong way** on both: the
first session on the case charged 100 g/L of seed where 28 is best, and the finest seed rather than
the coarsest. An agent designing for itself made that mistake and stayed there, 3.19 standard
deviations out against the tools' 1.94, and no number of further runs fixed it.

So "design of experiments saves experiments" is only half of it, and it is the half that holds where
the answer is a corner. Where the answer is not a corner, what design of experiments saves is the
answer.

**Tripling the seeds shrank the effect, twice.** At ten seeds the fermenter's saving in runs read 23%
and did not reach significance; at thirty it reads 12% and does. At ten seeds the crystalliser's gain
in quality read 1.98 standard deviations; at thirty it reads 1.25, and it is now settled where it was
not. Neither first estimate was wrong so much as loose, and on both occasions the loose end that moved
was the flattering one. A study of an agent is no different from a study of a process in this: the
effect an under-powered experiment reports is the one that happened to look largest, so the number to
quote is the one that survives more runs. Ten seeds a box is what this study now treats as a first
look, not a result.

**One factor at a time ends furthest from the best, everywhere**: 0.77 standard deviations worse than
the tools on the coating with Claude Opus 5.6 (p < 0.001), 1.28 worse with Claude Haiku 5.5
(p = 0.021), 1.03 worse with Claude Fable 5.2 (p = 0.002), 1.41 worse in the fermenter (p = 0.015) and
2.50 worse on the crystalliser (p < 0.001), its worst showing and the case with the interior optima.
Whether it also costs more runs depends on the model: Claude Opus 5.6 ground through 114
runs, 47 more than the tools; Claude Haiku 5.5 gave up after 31 and took its worse answer; Claude
Fable 5.2 used 68, which is fewer than the tools but not settled as fewer (p = 0.153). So "one factor
at a time costs more" is not the finding. "One factor at a time ends further from the best" is.

**Which model runs the study matters less than which method it uses.** On the coating with the tools,
Claude Haiku 5.5 used 63 runs, Claude Opus 5.6 used 67 and Claude Fable 5.2 used 58, and the three
ended 0.14, 0.06 and 0.07 standard deviations short. Claude Haiku 5.5 costs a twenty-seventh of Claude
Opus 5.6 a session and a thirty-fourth of Claude Fable 5.2. Without the tools, Claude Haiku 5.5 needed
89 runs and ended further out than either.

**Claude Fable 5.2 gives the clearest reading of what the tools are for.** Its two designed conditions
ended at the same shortfall to two decimal places, 0.07 against 0.07, and the tools got there in 58
runs against 85: a difference of 0.00 standard deviations in quality (p = 0.893) and 32% in runs
(p = 0.009). Where a smaller model's conditions differ a little in both, the largest model's differ in
one and not the other.

What these numbers are not: the shortfall in the fermenter is measured against a search of some 2000
batches, which no agent had the budget for, so 1.5 standard deviations short is not a failure. The
crystalliser's reference is a larger search still, 130,000 batches, but there the comparison between
conditions is what carries the finding rather than the distance to the reference.

One process shows the inversion, on one model. Whether it is interior optima that do it, or something
else the crystalliser happens to have, takes a fourth case with interior optima to say. That is the
next thing this study needs, not more seeds.

Claude Opus 5.6 and Claude Sonnet 5.6 decline the penicillin brief
------------------------------------------------------------------

Six sessions of the penicillin case ended at once with ``stop_reason: "refusal"``, under the category
``bio``, before any batch was run: five on Claude Opus 5.6 and one on Claude Sonnet 5.6. Claude Haiku
5.5 took the same brief and ran it ten times. The brief describes the published benchmark as it is:
a fed-batch penicillin fermentation, with phenylacetic acid, the precursor of penicillin G, among
the feeds. The wording was not changed to get past the classifier: where a model declines a
legitimate brief, that is something to report to the provider, not to work around.

So the penicillin case runs on Claude Haiku 5.5 today, and a session on another model records the
category it was declined under (``refusal`` in its ``summary.json``). What to do about it is
`issue 2072 <https://github.com/kgdunn/process-improve/issues/2072>`__; what else these sessions
leave is `issue 2073 <https://github.com/kgdunn/process-improve/issues/2073>`__.

Reading the sessions
--------------------

``scripts/doe_study_analysis.py`` prints the tables above from the sessions themselves: point it at the
folders the workflow's artifacts unpack to::

    uv run python scripts/doe_study_analysis.py study/*/

Running it again
----------------

#. Start one lab per session, each with its own port and log::

       uv run python scripts/doe_lab.py serve --case "impact (03), hypothesised" \
           --port 8815 --seed 11 --log runs/T-impact-1/lab.jsonl

#. Give each agent the brief, with its port and work folder.
#. Score every log at the end::

       uv run python scripts/doe_lab.py score runs/*/lab.jsonl
