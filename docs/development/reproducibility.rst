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
"the random seed changed". Today the codebase mixes:

- unseeded ``np.random.default_rng()`` calls inside production
  algorithms,
- hard-coded literal seeds (``np.random.default_rng(42)``,
  ``seed=0``) inside production algorithms,
- well-seeded paths that thread ``random_state`` through correctly,
- ``@tool_spec(rng={...})`` metadata that *describes* the contract
  but enforces nothing.

The result is that "this run is reproducible" is currently a vibe,
not a guarantee. This document pins the guarantee.

The contract
------------

1. **Every public function that touches an RNG MUST accept a
   ``random_state`` parameter.** The accepted types are
   ``int | numpy.random.Generator | None``, read as NumPy's
   ``numpy.random.default_rng`` reads them. (`SPEC 7
   <https://scientific-python.org/specs/spec-0007/>`_ asks for the same,
   under the name ``rng``; this package keeps ``random_state``.)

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
   turns a ``Generator`` into an int.

3. **Hard-coded literal seeds in production code are forbidden.**
   If a function currently does

   ::

       rng = np.random.default_rng(42)  # don't

   the ``42`` must move to the public signature as the default,
   and the function must use ``check_random_state`` to resolve it:

   ::

       def find_optimum(
           ...,
           *,
           random_state: int | np.random.Generator | None = None,
       ):
           rng = check_random_state(random_state)

4. **Unseeded ``default_rng()`` is forbidden except where
   "fresh noise on every call" is the documented contract.**
   The only such case currently is
   ``simulation.model.simulate``'s noise term, which is part of
   the simulator's documented behavior and is gated behind an
   explicit ``# Fresh noise: documented behavior, not an
   accident`` comment.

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

The behavior for callers that did not pass ``random_state`` is
preserved (``None`` falls through to an unseeded ``default_rng``).

For an algorithm whose documented public behavior was "always
seeded with 42", set ``default_seed=42`` in the
``@tool_spec(rng=...)`` metadata and accept ``random_state=None``
as a synonym; this preserves byte-equivalence for existing
callers.

What is *not* covered
---------------------

- The unseeded noise in ``simulation.model.simulate`` is
  deliberately *not* reproducible; that is the simulator's
  contract.
- The hard-coded plot seeds in ``surfaces.py`` /
  ``design_quality.py`` (seed for plot-only jitter) are
  in-scope for the migration but are low priority -- a plot
  with shifted-by-one jitter is not a correctness failure.
- Numerical reproducibility across NumPy major versions is
  out of scope (NumPy ships RNG algorithm changes on a
  documented schedule).

.. _rng_open_work:

Open work
---------

Aspects of the contract that are not yet implemented:

- Migration of the existing offenders is tracked in
  `SEC-21 sub-item 9 <https://github.com/kgdunn/process-improve/issues/270>`_
  (Resampler), the relevant SEC-33 sub-item
  `(#282) <https://github.com/kgdunn/process-improve/issues/282>`_
  (``optimization.py:564``), and
  `ENG-08 (#290) <https://github.com/kgdunn/process-improve/issues/290>`_
  itself for the remaining call sites.

Cross-references
----------------

- :doc:`error_handling` -- warnings vs. errors policy.
- :doc:`deprecation_policy` -- migrating existing callers.
- NumPy's `default_rng <https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng>`_
  is the reference for what ``check_random_state`` does with a seed.
