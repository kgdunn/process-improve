Reproducibility Contract (RNG Handling)
=======================================

.. note::

   This document is the canonical policy for randomness in
   ``process-improve``. Tracks
   `ENG-08 <https://github.com/kgdunn/process-improve/issues/290>`_.

Why one contract?
-----------------

Reproducibility of a fitted model, a bootstrap interval, or an
optimization result is part of the package's value proposition. A
chemometrics or DoE user comparing two runs across a software
upgrade has to be able to distinguish "the algorithm changed" from
"the random seed changed". So every function that draws follows the
rules below, and the few seeds that the library fixes itself are listed
in one place, each with its reason.

The contract
------------

1. **Every public function that touches an RNG MUST accept a
   ``random_state`` parameter.** The accepted types are
   ``int | numpy.random.Generator | None``, read as NumPy's
   ``numpy.random.default_rng`` reads them. (`SPEC 7
   <https://scientific-python.org/specs/spec-0007/>`_ uses the name
   ``rng``, and takes all that ``default_rng`` takes, such as a sequence
   of ints or a ``SeedSequence``; this package keeps ``random_state`` and
   the three types.) Two
   older names do not follow the rule, and a new function does not copy
   them: ``interactions.stability_selection`` takes ``seed``, and
   ``DesignRegion.sample`` and ``DesignRegion.sample_frame`` take a
   ``Generator`` as ``rng``.

   ::

       def bootstrap(
           self,
           X: pd.DataFrame,
           *,
           n_boot: int = 1000,
           random_state: int | np.random.Generator | None = None,
       ) -> ...:

2. **Resolve ``random_state`` once at function entry** using the
   helper :func:`process_improve._random.check_random_state`, which
   returns a :class:`numpy.random.Generator`:

   - ``None`` -> a fresh, unseeded ``np.random.default_rng()``.
   - ``int`` -> ``np.random.default_rng(int)``.
   - ``Generator`` -> returned as-is.
   - Anything else, a ``bool`` or a list included -> ``TypeError``.

   Use the resolved ``Generator`` for all draws inside the
   function; never call ``np.random.*`` directly.

   scikit-learn's function of the same name takes ``None``, an int or a
   legacy ``RandomState``, reads ``None`` as NumPy's global state, and
   refuses a ``Generator``; so a seed goes to a scikit-learn splitter
   through :func:`process_improve._random.sklearn_random_state`, which
   turns a ``Generator`` into an int. It passes ``None`` and any other
   value on as they are, for scikit-learn to read or refuse.

3. **A seed fixed by the library is forbidden, with two exceptions.**
   If a function currently does

   ::

       rng = np.random.default_rng(42)  # don't

   the ``42`` must move to the public signature as the default,
   and the function must use ``check_random_state`` to resolve it:

   ::

       def find_optimum(
           ...,
           *,
           random_state: int | np.random.Generator | None = 42,
       ):
           rng = check_random_state(random_state)

   *A fixed internal sample* is allowed: points that stand in for a
   grid or for an exhaustive list, such as quadrature points, the starts
   of a search, the candidates of a region or the points of a check. It
   must not follow the caller's seed, because two designs are then
   compared on different points, or one region has different candidates
   from call to call. The line above the call says so, what the sample
   is for and why it is fixed::

       # Fixed sample: quadrature points for I, the same for every design, so that designs are compared alike.
       sample = region.sample(_REGION_SAMPLES, np.random.default_rng(_REGION_SEED))

   *A fixed draw of a reference distribution* exists in a few analyses,
   such as Lenth's margins, the p-values of the residuals' tests and the tests of
   an OMARS design. The seed is a number, or is made from the size of
   the problem, so the same data give the same p-value, critical value
   or error rate in every call. That value is an estimate from one draw:
   it carries a Monte Carlo error, which the caller cannot see by
   changing a seed. Its size, for one of them: drawn again with 20
   other seeds, the simultaneous margin of Lenth's t ratio for 15
   contrasts has a standard deviation of about 1% of its value, so its
   second decimal is not settled, and a result that close to the margin
   is not decided by it (``tests/test_fixed_seeds.py`` holds the 1%).
   The line above the call names the value::

       # Fixed draw: the reference distribution of the margins and p-values.
       rng = np.random.default_rng([n_runs, n_terms])

   Do not add another without asking the maintainer: a new function
   that simulates a reference distribution takes ``random_state``.

   ``tests/test_fixed_seeds.py`` lists each call of both kinds with its
   reason (``FIXED_SAMPLES`` and ``FIXED_DRAWS``). It reads the source of
   the package, and fails on a call that is not listed or that lacks its
   comment.

4. **An unseeded ``default_rng()`` is forbidden.** Fresh noise on
   every call comes from ``random_state=None``, resolved by
   ``check_random_state``. ``simulation.model.simulate`` has that
   default on purpose: two runs of a real process at the same settings
   do not give the same number. The global generators, ``np.random.*``
   and Python's ``random.*``, are never drawn from or seeded, since
   that changes the draws of the user's own program. There are two
   exceptions. ``_global_numpy_seed`` in ``experiments/designs_optimal.py``:
   pyoptex draws from NumPy's global generator, so it is seeded from the
   caller's ``random_state`` for the length of the call, and its state
   is put back. And the folds that a scikit-learn splitter draws, in
   ``PLS.select_n_components``, ``cross_validate`` and ``nested_cv`` among
   others: with ``random_state=None`` scikit-learn draws them from NumPy's
   global generator, which moves on.

5. **Every ``@tool_spec`` that touches an RNG MUST declare its
   contract via the ``rng=`` metadata**:

   ::

       @tool_spec(
           name="bootstrap_pca",
           ...,
           rng={
               "uses_rng": True,
               "seed_param": "random_state",
               "default_seed": 0,
           },
       )

   The ``seed_param`` field is the name of the kwarg the
   reproducibility test in (6) exercises. Deterministic
   tools declare ``{"uses_rng": False}``.

6. **``@tool_spec`` checks the declaration in (5); a test checks
   the behavior.** At decoration it rejects an ``rng=`` dict without
   a boolean ``uses_rng`` key, with an unknown key, with a
   ``seed_param`` or ``default_seed`` on a tool that declares
   ``{"uses_rng": False}``, or with a ``default_seed`` but no
   ``seed_param``. ``tests/test_tool_reproducibility.py`` runs
   each registered tool twice on a sample input, through
   ``execute_tool_call``, and compares the JSON of the two outputs
   byte for byte: a tool that declares ``{"uses_rng": True}`` gets
   its ``default_seed`` through its ``seed_param``, and must also
   give another output for another seed; any other tool gets no
   seed. A tool that gives a new output on each call by design
   (``create_simulator``, ``simulate_process``) is listed there with
   the reason instead. A tool registered with neither a sample input
   nor a reason fails the test. The same file fails a tool whose input
   has a ``random_state`` or ``seed`` field that its ``rng=`` does not
   name as ``seed_param``, with the field's default as ``default_seed``.

How to migrate an existing function
-----------------------------------

Most production paths are one mechanical edit:

Before:

::

    def my_thing(...):
        rng = np.random.default_rng()        # or np.random.default_rng(42)
        ...

After:

::

    def my_thing(
        ...,
        *,
        random_state: int | np.random.Generator | None = None,
    ):
        rng = check_random_state(random_state)
        ...

A function that drew without a seed keeps that behavior: ``None`` gives
an unseeded ``default_rng``. A function whose seed was a literal keeps
its numbers when that literal becomes the default, in the signature
(``random_state=42``) and as ``default_seed`` in the
``@tool_spec(rng=...)`` metadata.

What is *not* covered
---------------------

- Numerical reproducibility across NumPy major versions is
  out of scope (NumPy ships RNG algorithm changes on a
  documented schedule).

Cross-references
----------------

- :doc:`error_handling` -- warnings vs. errors policy.
- :doc:`deprecation_policy` -- migrating existing callers.
- NumPy's `default_rng <https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng>`_
  is the reference for what ``check_random_state`` does with a seed.
