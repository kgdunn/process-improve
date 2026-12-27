Design families and how each one is checked
===========================================

Every design below comes from one call, ``generate_design(factors, design_type, ...)``.
Each construction is checked against its published definition by a test class in
`tests/test_doe_conformance.py
<https://github.com/kgdunn/process-improve/blob/main/tests/test_doe_conformance.py>`_,
so a change that breaks the defining property fails the test suite.

.. image:: /_static/readme/design-gallery-light.png
   :class: only-light
   :width: 640px
   :align: center
   :alt: Sixteen designs drawn from generate_design, from supersaturated and Plackett-Burman
         screening designs to response-surface, optimal, mixture and space-filling designs

.. image:: /_static/readme/design-gallery-dark.png
   :class: only-dark
   :width: 640px
   :align: center
   :alt: Sixteen designs drawn from generate_design, from supersaturated and Plackett-Burman
         screening designs to response-surface, optimal, mixture and space-filling designs

The script that draws the gallery, ``tools/branding/design_gallery.py``, makes every design in it
with one ``generate_design`` call.

.. list-table::
   :header-rows: 1
   :widths: 22 20 40 18

   * - Family
     - ``design_type``
     - Defining property checked
     - Test class
   * - Full factorial, two-level and mixed-level
     - ``"full_factorial"``
     - Every combination of levels exactly once, two-level and mixed-level
     - ``TestFullFactorial``
   * - Fractional factorial
     - ``"fractional_factorial"``
     - Resolution and run count of the minimum-aberration fraction
     - ``TestFractionalFactorial``
   * - Plackett-Burman
     - ``"plackett_burman"``
     - Columns of a Hadamard matrix: :math:`H'H = N I`; the columns of least aliasing,
       counted from every set's :math:`J`-characteristics; run count from a budget
     - ``TestPlackettBurman``
   * - Definitive screening (DSD)
     - ``"dsd"``
     - Conference matrix :math:`C'C = (m-1) I`, foldover, main effects orthogonal
       to every second-order term; fake factors from a run budget
     - ``TestDefinitiveScreening``, ``TestDSDFakeFactors``
   * - Supersaturated
     - ``"supersaturated"``
     - Balanced columns, :math:`E(s^2)` at or near its lower bound
     - ``TestSupersaturated``
   * - Group-orthogonal supersaturated (GO-SSD)
     - ``"go_ssd"``
     - :math:`X = H \otimes T`: groups orthogonal to each other, each of rank :math:`w`, balanced
       columns, :math:`UE(s^2)` at its lower bound; Tables 1 to 3 of Jones et al. (2020)
     - ``tests/test_go_ssd.py``
   * - Taguchi orthogonal array
     - ``"taguchi"``
     - Strength 2: every pair of columns balanced
     - ``TestTaguchi``
   * - Main-effects plan, factors of any level counts
     - ``"main_effects_plan"``
     - An orthogonal array where one is known to exist, and a built array is one;
       else the least total chi-square between the columns, against a lower bound
       worked in the test
     - ``tests/test_main_effects_plan.py``
   * - Box-Behnken
     - ``"box_behnken"``
     - Published run counts (Box and Behnken 1960), including the 6- and
       7-factor designs
     - ``TestBoxBehnken``
   * - Doehlert (uniform shell)
     - ``"doehlert"``
     - ``k^2 + k + 1`` runs at full quadratic rank for 2 to 10 factors; the levels
       5, 7 and 3; Montgomery's hexagon (Problem 11.10); a move keeps ``2k`` runs
       and another factor adds ``2(k + 1)``
     - ``tests/test_doehlert.py``
   * - Regular simplex (Box 1952)
     - ``"regular_simplex"``
     - ``k + 1`` runs with orthogonal columns, every run and every edge alike; Box and
       Draper's table for three factors and Exercise 15.9's edges
     - ``tests/test_designs_saturated.py``
   * - Koshal (one factor at a time)
     - ``"koshal"``
     - A run per coefficient, at full rank; Box and Draper's Tables 15.14a and 15.15
     - ``tests/test_designs_saturated.py``
   * - Three-level screening (Xu, Cheng and Wu 2004)
     - ``"three_level_screening"``
     - 27 runs in up to 13 factors, an orthogonal array whose every five factors fit the full
       quadratic model; Box and Draper's Table 15.10
     - ``tests/test_designs_three_level_screening.py``
   * - Central composite (CCD)
     - ``"ccd"``
     - Rotatable :math:`\alpha = F^{1/4}`; orthogonal :math:`\alpha` makes the
       quadratic columns orthogonal
     - ``TestCentralComposite``
   * - Small composite (CCD, ``cube="fractional"`` or ``"plackett_burman"``)
     - ``"ccd"``
     - The full quadratic model fits, with a center run; Hartley's six points for two
       factors, and the 22 runs on five columns of the 12-run Plackett-Burman design
       (Box and Draper, Tables 15.12 and 15.13)
     - ``tests/test_designs_small_composite.py``
   * - OMARS
     - ``"omars"``
     - Main effects orthogonal to each other and to every second-order term
     - ``TestOMARS``
   * - Mixture: simplex and extreme vertices
     - ``"mixture"``
     - Simplex-centroid size :math:`2^q - 1`; every blend sums to 1 and respects
       its bounds
     - ``TestMixture``
   * - Mixture screening (Snee and Marquardt)
     - ``"mixture_screening"``
     - ``3q + 1`` blends: pure, axial check, centroid and end effect; in
       L-pseudocomponents under lower bounds; each Cox effect and its standard error
       against a direct contrast of the linear fit. A region that upper bounds or
       constraints cut: ``q + 10`` runs, D-optimal vertices and their centroid, against
       the published eight-component design
     - ``tests/test_mixture_screening.py``
   * - Simplex centroid (Scheffé) and extreme vertices (McLean and Anderson)
     - ``"simplex_centroid"``, ``"extreme_vertices"``
     - The ``2^q - 1`` equal blends, in L-pseudocomponents under lower bounds; the
       flare design of Box and Draper (2007), Table 17.3: eight vertices, six facet
       centroids and the centroid; the design of each ``face_dimension``, its face
       counts checked against every set of active constraints, and Gorman's region of
       Exercise 17.3
     - ``tests/test_mixture_centroid_designs.py``
   * - D-, I-, A- and E-optimal
     - ``"d_optimal"``, ``"i_optimal"``, ``"a_optimal"``, ``"e_optimal"``
     - Runs satisfy the constraints; each criterion is best on its own measure
     - ``TestOptimal``
   * - Bayesian D-optimal
     - ``"d_optimal"`` with ``potential_terms``
     - The designs DuMouchel and Jones (1994) report for four factors in nine runs: a
       three-level orthogonal array, a two-level design, a center run with four foldover pairs
     - ``TestBayesianDOptimal``
   * - Alias-optimal
     - ``"alias_optimal"``
     - Six factors in twelve runs: no main effect biased by an interaction, at 91.8% of
       the D-optimal design's efficiency; the resolution IV half fraction in eight runs
     - ``TestAliasOptimal``
   * - G- and K-optimal
     - ``"g_optimal"``, ``"k_optimal"``
     - Best G-efficiency and smallest condition number; the :math:`2^k`
       factorial is G-optimal for a first-order model
     - ``TestGAndKOptimal``
   * - Space-filling
     - ``"latin_hypercube"``, ``"maximin_lhs"``, ``"maximin"``, ``"uniform"``,
       ``"sobol"``, ``"halton"``, ``"maxpro"``
     - One run per slice (Latin hypercube), spread, discrepancy, Sobol balance,
       MaxPro projections in constrained and mixture regions
     - ``TestSpaceFilling``, ``TestMaxPro``
   * - Audze-Eglais (least potential energy)
     - ``"audze_eglais"``
     - The energy from its definition; the corners, the 3 by 3 grid, the cube and
       the simplex lattice with their energies worked by hand; no bounded search
       of the definition does better; the same energy at every seed
     - ``tests/test_audze_eglais.py``
   * - Maximum entropy
     - ``"maximum_entropy"``
     - The log determinant from its definition; the corners, the 3 by 3 grid and the
       cube with their determinants worked by hand; no run has a better place; no
       bounded search of the definition does better; the maximin design as ``theta``
       grows, against the known packings of 6, 7 and 8 points in a square
     - ``tests/test_maximum_entropy.py``
   * - Integrated mean squared error (IMSE)
     - ``"imse"``
     - The integrated error from its definition, by quadrature, and from the fitted
       model's standard errors; the pair, the square and each with its center, by
       symmetry; the two tetrahedra of 8 runs; no bounded search of the definition
       does better; the same error at every seed; a lower error than every other
       method
     - ``tests/test_imse.py``
   * - Clustered MaxPro
     - ``"clustered_maxpro"``
     - One run from each Ward cluster of a sample of the region; the best set of
       runs on a small sample; the MaxPro criterion with categorical factors, from
       its definition
     - ``tests/test_clustered_maxpro.py``
   * - Space-filling runs added to a design
     - ``augment_design(..., "add_runs_space_filling")``
     - The center beside a factorial, the 3 by 3 grid beside its corners, the best pair of
       a grid, an independent search of the MaxPro criterion, blends beside a lattice
     - ``tests/test_augment_space_filling.py``

Blocking (``n_blocks``) is checked separately in ``tests/test_blocking.py`` and
``tests/test_blocks_name_what_they_confound.py``: a two-level factorial gives whole
replicates to the blocks where it can, and is otherwise blocked by confounding
high-order interactions, so main effects and unconfounded two-factor interactions keep
their full information; a
central composite design is blocked by its cube and axial portions, orthogonally to
every term of the quadratic model with the default axial distance; other designs
are blocked by exchange.

References
----------

- Box, G. E. P. (1952). Multi-factor designs of first order. *Biometrika*, 39(1-2), 49-57.
- Box, G. E. P. and Behnken, D. W. (1960). Some new three level designs for the study of
  quantitative variables. *Technometrics*, 2(4), 455-475.
- Box, G. E. P. and Draper, N. R. (2007). *Response Surfaces, Mixtures, and Ridge Analyses*, 2nd
  edition. Wiley.
- DuMouchel, W. and Jones, B. (1994). A simple Bayesian modification of D-optimal designs to reduce
  dependence on an assumed model. *Technometrics*, 36(1), 37-47.
- Jones, B., Lekivetz, R., Majumdar, D., Nachtsheim, C. J. and Stallrich, J. W. (2020).
  Construction, properties, and analysis of group-orthogonal supersaturated designs.
  *Technometrics*, 62(3), 403-414.
- Xu, H., Cheng, S.-W. and Wu, C. F. J. (2004). Optimal projective three-level designs for factor
  screening and interaction detection. *Technometrics*, 46(3), 280-292.
