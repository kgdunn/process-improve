.. _covering-arrays:

Covering arrays: every combination of a few factors, in at least one run
========================================================================

Some failures need two or three settings together: a browser with one operating system, a seal
with one grade of oil, an ingredient with one supplier's batch. Each setting alone works. To find
such a failure, a set of runs must hold every combination of the levels of every two factors, or
of every three.

A *covering array* of strength 2 does that for every two factors, and one of strength 3 for every
three. It is a plan for finding a failure, not for estimating effects, so it needs far fewer runs
than a factorial design. :func:`~process_improve.experiments.covering_array` builds one.

Ten settings in six runs
------------------------

Ten options are each on or off. There are 1024 combinations of all ten. Six runs hold all four
on/off pairs of every two options:

.. code-block:: python

   from process_improve.experiments import covering_array

   names = ["cache", "compress", "encrypt", "log", "retry", "batch", "async", "proxy", "trace", "debug"]
   options = {name: ["off", "on"] for name in names}

   result = covering_array(options, strength=2, random_state=0)
   print(len(result["design"]), result["lower_bound"])
   # 6 6
   print(result["design"].T.to_string())
   #             0    1    2    3    4    5
   # cache     off   on   on   on  off  off
   # compress  off   on   on  off   on  off
   # encrypt   off   on   on  off  off   on
   # log       off   on  off   on   on  off
   # retry     off   on  off   on  off   on
   # batch     off   on  off  off   on   on
   # async     off  off   on   on   on  off
   # proxy     off  off   on   on  off   on
   # trace     off  off   on  off   on   on
   # debug     off  off  off   on   on   on

``lower_bound`` is a number of runs that no covering array for these factors is below. Here the
design has that many runs, so no smaller one exists.

Factors with different numbers of levels
----------------------------------------

The factors may differ in their number of levels, and the levels are your own values. A higher
``strength`` covers the combinations of more factors, and takes more runs.

.. code-block:: python

   levels = {
       "browser": ["chrome", "firefox", "safari"],
       "system": ["linux", "mac", "windows"],
       "screen": ["small", "large"],
       "locale": ["en", "de", "fr", "ja"],
   }
   for strength in (2, 3):
       result = covering_array(levels, strength=strength, random_state=0)
       print(strength, len(result["design"]), result["lower_bound"])
   # 2 12 12
   # 3 36 36

The full factorial has 72 runs.

A higher strength for some factors
----------------------------------

When a failure is more likely among a few of the factors, those factors can have a higher strength
than the others: ``higher_strength`` takes each set of factors with its strength. This is a
covering array of *variable strength*. Here eight factors have three levels each, and the first
three of them may fail in threes:

.. code-block:: python

   eight = {f"x{i}": ["a", "b", "c"] for i in range(1, 9)}
   for strength, higher in ((2, None), (2, [(["x1", "x2", "x3"], 3)]), (3, None)):
       mixed = covering_array(eight, strength=strength, higher_strength=higher, random_state=0)
       print(strength, higher is not None, len(mixed["design"]), mixed["lower_bound"])
   # 2 False 14 9
   # 2 True 27 27
   # 3 False 49 27

The 27 combinations of ``x1``, ``x2`` and ``x3`` need 27 runs, and those runs also hold every pair
of the eight factors. Strength 3 for all eight factors takes 49 runs.

Combinations that cannot be run
-------------------------------

Give the combinations that cannot be run together as ``disallowed``. No run holds one, and a
combination that no allowed run can hold is not asked for.

.. code-block:: python

   not_together = [
       {"browser": "safari", "system": "linux"},
       {"browser": "safari", "system": "windows"},
   ]
   result = covering_array(levels, strength=2, disallowed=not_together, random_state=0)
   design = result["design"]
   print(len(design), result["lower_bound"])
   # 14 12

The bound is not always a run count that can be reached. Here ``safari`` runs on ``mac`` only, so
its four locales take four ``mac`` runs, and ``chrome`` and ``firefox`` need a ``mac`` run each.
With four runs for the locales on each of the other two systems, 14 runs is the smallest array.

The same combinations can be given as a rule that holds for the runs that cannot be made. The
rule is checked on every combination of the levels it names, so it disallows the same
combinations, and here it gives the same array:

.. code-block:: python

   same = covering_array(
       levels, strength=2, disallowed=["browser == 'safari' and system != 'mac'"], random_state=0
   )
   print(same["design"].equals(design))
   # True

A rule compares factors with their levels (``==``, ``!=``, ``<``, ``<=``, ``>``, ``>=``) and joins
the comparisons with ``and``, ``or`` and ``not``. Numeric levels can be compared by size, as in
``"cores > 4 and memory < 8"``, and a list may hold both rules and combinations. A level that a
rule compares a factor with must be one of that factor's levels, so a misspelt level is refused.
A factor with the levels ``True`` and ``False`` stands alone, as in ``"not flag and cores > 4"``,
and a factor whose name is not a plain word, or is a Python keyword, goes in back-ticks:
``"`cpu cores` > 2"``.

Runs already made
-----------------

Give runs that are already made as ``existing_runs``. The array keeps them, first and in their
order, and adds runs only for the combinations they do not hold. Here four runs from an earlier
test are kept, and ten runs are added:

.. code-block:: python

   import pandas as pd

   made = pd.DataFrame(
       {
           "browser": ["chrome", "chrome", "firefox", "safari"],
           "system": ["linux", "windows", "mac", "mac"],
           "screen": ["large", "small", "large", "small"],
           "locale": ["en", "de", "en", "fr"],
       }
   )
   seeded = covering_array(levels, strength=2, disallowed=not_together, existing_runs=made, random_state=0)
   print(len(seeded["design"]), seeded["lower_bound"])
   # 14 12

The array without the runs made has 14 runs too, so here the four runs already made take no
extra run.

Each combination in more than one run
-------------------------------------

A failure that does not show every time, such as a timeout, can pass in the one run that holds
its combination, and a run can be lost. With ``times=2`` every combination is in at least two
runs. For the ten options above, the array takes 10 runs, fewer than two copies of the six-run
array:

.. code-block:: python

   twice = covering_array(options, strength=2, times=2, random_state=0)
   print(len(twice["design"]), twice["lower_bound"])
   # 10 8

Each pair of options has four combinations, each needed in two runs, so no such array has fewer
than 8 runs. ``existing_runs`` and ``disallowed`` work as before: a combination that the runs
already made hold once needs one more run.

How much a set of runs covers
-----------------------------

:func:`~process_improve.experiments.combination_coverage` gives the fraction of the combinations
that a set of runs holds, for the runs of this function or for a test plan of your own. The 14
runs hold every pair that can be run, and over half of the combinations of three factors:

.. code-block:: python

   from process_improve.experiments import combination_coverage

   print(combination_coverage(design, strength=2, levels=levels, disallowed=not_together))
   # 1.0
   print(round(combination_coverage(design, strength=3, levels=levels, disallowed=not_together), 3))
   # 0.567

With ``times``, a combination counts only when at least that many runs hold it. The six-run
array of the ten options holds half of their pairs twice, and the ten-run array all of them:

.. code-block:: python

   once = covering_array(options, strength=2, random_state=0)["design"]
   print(combination_coverage(once, strength=2, times=2))
   # 0.5
   print(combination_coverage(twice["design"], strength=2, times=2))
   # 1.0

With ``higher_strength``, the combinations of a set of factors are counted at its strength beside
those of any ``strength`` factors, so an array of variable strength is checked in one call. Of the
eight three-level factors above, the 14 runs that hold every pair hold 12 of the 27 combinations
of ``x1``, ``x2`` and ``x3``, and the 27 runs built for them hold all:

.. code-block:: python

   higher = [(["x1", "x2", "x3"], 3)]
   for sets in (None, higher):
       runs = covering_array(eight, strength=2, higher_strength=sets, random_state=0)["design"]
       print(len(runs), round(combination_coverage(runs, strength=2, higher_strength=higher), 3))
   # 14 0.946
   # 27 1.0

Pass ``levels`` when a level may be in no run at all. Without it, the levels are those found in
the runs, and a level that is missing from every run is not counted as missed.

From the failed runs to the cause
---------------------------------

After the runs, :func:`~process_improve.experiments.failing_combinations` lists the combinations
that are in failing runs and in no passing run. Suppose that ``firefox`` with the ``ja`` locale
fails:

.. code-block:: python

   from process_improve.experiments import failing_combinations

   passed = ~((design["browser"] == "firefox") & (design["locale"] == "ja"))
   print(failing_combinations(design, passed, strength=2).to_string())
   #                                combination  n_factors  n_failing_runs
   # 0   {'browser': 'firefox', 'locale': 'ja'}          2               2
   # 1  {'browser': 'firefox', 'system': 'mac'}          2               1
   # 2      {'system': 'linux', 'locale': 'ja'}          2               1
   # 3      {'screen': 'small', 'locale': 'ja'}          2               1

The cause is first in the list, because it is in both failing runs. The other three are each in
one failing run and in no passing run, so these runs alone cannot rule them out. A covering array
shows that a failing combination exists; it does not always say which one. Run each candidate
again, with the other factors changed, to confirm it. With ``higher_strength``, the combinations of
up to a set's strength of its factors are candidates too, for runs built with that set.

How the array is built
----------------------

The function starts from the smallest of up to three arrays, and then removes runs.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Factors
     - Runs
   * - Two-level factors, strength 2
     - The smallest there is when ``times`` is 1: 6 runs for up to 10 factors, 7 for up to 15, 8 for
       up to 35 (Katona, 1973; Kleitman and Spencer, 1973)
   * - At most ``q + 1`` factors of at most ``q`` levels, ``q`` a prime power
     - ``q ** strength``, the smallest there is when a set of ``strength`` factors has ``q`` levels each
   * - Any others, and all factors with ``disallowed``
     - A greedy array, which a search then makes smaller

The search removes one run and rewrites the others until every combination is held again, and
repeats until it finds no array with one run fewer. Its arrays are not always the smallest that
are known: for eight three-level factors at strength 2 it gives 13 or 14 runs against a bound of
9, and with many factors it can be further from the smallest.

Limits
------

- The design is a covering array for certain. Its run count is the smallest only where it equals
  ``lower_bound``, or where an argument such as the one above shows it.
- At most 2,000,000 combinations are covered. Lower ``strength`` or leave out factors for more.
- Every combination is asked for the same number of times: there is no way to ask for some
  combinations in more runs than others.
- With ``times`` above 1 the array can have a few runs more than ``times`` copies of the array
  for ``times=1``: 354 runs against three copies of 117 for ten 10-level factors.
- A covering array does not estimate the effect of a factor. Use
  :func:`~process_improve.experiments.generate_design` for that.

References
----------

- Katona, G. O. H. (1973). Two applications (for search theory and truth functions) of Sperner type
  theorems. *Periodica Mathematica Hungarica*, 3(1-2), 19-26.
- Kleitman, D. J. and Spencer, J. (1973). Families of k-independent sets. *Discrete Mathematics*,
  6(3), 255-262.
