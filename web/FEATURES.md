# Factorial: what the app does

Factorial is the browser app of `process-improve`, at <https://factori.al/>. It plans a
designed experiment, takes its results, analyzes them and says what to run next, in four
steps: Design, Run, Learn and Next. Python runs inside the browser tab, so a study never
reaches a server.

This document lists what the app does today. Use it to describe the app elsewhere. Three
rules keep it true:

- It holds what the app does as built from this commit, and nothing planned. What the app
  does not do is under [What it does not do](#what-it-does-not-do).
- A change to the app that a reader of the app would notice changes this document in the same
  pull request ([`CONTRIBUTING.md`](../CONTRIBUTING.md#the-browser-app-is-tested)).
- [`tests/web/page/test_features.py`](../tests/web/page/test_features.py) fails when a design,
  a chart, a process to practice on, a limit or a count below is not what the app has, or
  when a design the library makes is not listed with what the library and the app take for it.

The app's own page, [features.html](features.html), shows this document to its readers, so it
is written for them:

- **Plain words first.** Each point opens with what it means for the person using the app, as
  a sentence in bold that ends with its period.
  What only a statistician asks, or the person who looks after the computers, goes on an
  indented line under the point that starts with *Details:*. The page shows that line when
  it is asked for, and a button in each part opens every such line of that part.
- **Headings are the page's parts.** A `##` heading is a step of a study. A `###` heading is
  a part that folds, and the line in italics under it is what the fold says while closed.
- **A point can end with "Show me".** It is a link to `https://factori.al/?example=<name>&show=<part>`
  (or `?book=<name>`): the app opens that example at the part of its page with that id. On
  the page the link stays within the copy of the app it is served from.
- **A chart has its picture.** It is on a line of its own under the chart's point,
  `![](chart-pictures/<key>.webp)`, where the key is the chart's in `CHARTS` (`web/logic.js`). The
  page puts it above the point. [`CONTRIBUTING.md`](../CONTRIBUTING.md#the-browser-app-is-tested)
  says how the pictures are drawn again.

Counts marked "(Nov 2026)" come from the build of 14 November 2026, and those marked "(Dec 2026)" from the
build of 13 December 2026. They only grow.

<!-- features.html shows what follows -->

## In one minute

- **No account.** Nothing to install and nothing to sign up for:
  open a web page and start. Factorial wants to know as little about you as it can, and only
  as much as makes it a useful tool. It costs nothing, and the code is open source.
- **Your data stays on your device.** What you type and what you measure never leave your
  browser.
- **Works with no network.** After one visit the app opens and runs offline: in a plant, a
  lab or a plane.
- **17 designs.** One form makes them all, from a full factorial to optimal, space-filling and
  mixture designs, also when some settings cannot be run.
- **From a question to a recommendation.** Say what you want to learn. The app lists the
  designs that can answer it, analyzes your results, finds the best settings, and says what
  to run next.
- **Plain words.** Findings are written as sentences from the numbers alone, with no language
  model: the same results give the same words.
- **17 charts.** Each opens large, saves as an image, and shows the Python code that draws
  it. A
  run pointed at on one chart is marked on the others and in the run sheet.
- **Charts that are accurate and good to look at.** Factorial aims for both. Surfaces and
  maps are drawn in batlow, a Scientific colour map: a step in the color is a step in the
  value, and it reads in gray and without telling red from green. Settings offers three more.
- **Nothing hidden.** Every step shows Python code that gives the same numbers. A study
  leaves as a workbook, a notebook, a report, a file or a link.
- **Checked against print.** The design catalog opens more than 1,000 published designs and
  experiments in the app. Where a source prints its results, the app lists them beside its
  own.

## Design

### Choose a design

*17 designs in one list, each for a kind of question.*

The design list holds 17 designs, in two groups: the six most used, then the rest, with the
four mixture designs under a heading of their own.

- **Full factorial (2-level).** For 1 to 7 factors. Every combination of low and high: the
  whole picture, for a few factors.
  - *Details:* Mixed levels with a categorical factor of 3 to 8 levels.
- **Fractional factorial (2-level).** For 3 to 24 factors. A chosen part of the full factorial:
  many factors in few runs, at the price of some effects being mixed together.
  - *Details:* Resolution III, IV or V; minimum aberration; chosen on a grid of runs against
    factors.
- **Plackett-Burman screening.** For 2 to 40 factors. Finds which of many factors matter, in
  very few runs.
- **Taguchi orthogonal array.** For 2 to 40 factors. A standard array for the effect of each
  factor on its own.
  - *Details:* Each numeric factor at two levels or at three. The factors take the array's
    columns that alias them least: four two-level factors in the L8 are a resolution IV fraction.
- **Definitive screening (DSD).** For 3 to 40 factors. Screens many factors at three levels, so
  an effect that curves shows too.
  - *Details:* 3 or 4 factors take 13 runs, not the smallest design's 9, so that a model with
    curves and interactions fits any 3 of the factors.
- **OMARS (three levels, runs you choose).** For 3 to 5 factors. As a definitive screening
  design, in the number of runs you choose: more runs sharpen the curves and the interactions.
  - *Details:* Up to 41 runs.
- **Box-Behnken.** For 3 to 7 factors. For a response that curves, to find its best point, with
  no run at the extreme corners.
- **Central composite (CCD).** For 2 to 7 factors. For a response that curves, to find its best
  point: a factorial with runs added along each factor and at the center.
  - *Details:* Face-centered, rotatable, orthogonal, or an axial distance you type.
- **D-optimal.** For 2 to 40 factors. The runs that pin down your model's effects best, for the
  number of runs you can afford, inside any limits on the settings.
  - *Details:* For a model of up to 91 coefficients: any model in up to 12 factors, and the
    main effects in up to 40. The three optimal designs take a categorical factor of 2 to 8
    levels beside the numeric ones, and choose each run's level with its settings. Such a
    factor has no square, and one of L levels is L - 1 coefficients in its main effect and in
    each of its interactions; the count under Runs, and the runs a design opens with, say so.
- **I-optimal.** For 2 to 40 factors. The runs that predict best across the ranges, for the
  number of runs you can afford, inside any limits on the settings.
  - *Details:* For a model of up to 91 coefficients, as the D-optimal design is.
- **A-optimal.** For 2 to 40 factors. The runs that know every effect of your model about
  equally well, for the number of runs you can afford, inside any limits on the settings.
  - *Details:* For a model of up to 91 coefficients, as the D-optimal design is.
- **Space-filling (Latin hypercube).** For 2 to 8 factors. Runs spread evenly through the
  ranges, for a response whose shape is unknown, or for a machine-learning model.
  - *Details:* Maximin; up to 200 runs.
- **Space-filling (Sobol sequence).** For 2 to 8 factors. Runs spread through the ranges
  evenly, quick at any size.
  - *Details:* Up to 200 runs.
- **Simplex lattice (mixture).** For 3 to 6 factors. For a recipe whose parts add up to a
  whole: each part alone and the even blends of them.
  - *Details:* Degree 1 or 2.
- **Simplex centroid (mixture).** For 3 or 4 factors. For a recipe: every blend of equal parts.
- **Extreme vertices (mixture with bounds).** For 3 to 6 factors. For a recipe in which each
  part has a least and a most, or the parts have limits together.
  - *Details:* A lower and an upper proportion for each component, or limits on the blends such
    as `A + B <= 0.6` or `A <= 2 * B`, which the run sheet keeps to. The blends are the ones the
    model needs, or the reader names them: the vertices alone, or with the centroids of the faces
    up to a dimension, from the edges' midpoints to the overall centroid. Blends and replicates that
    make more than 2000 runs, the most a study holds, are refused.
- **Mixture with process variables (optimal).** For 3 to 8 factors. For a recipe made at
  settings of a process, such as a coating at a thickness: which parts matter, and whether the
  process changes how they act.
  - *Details:* Two components or more and one process variable or more; a switch on each factor
    row says which it is. The model is the linear or quadratic blending model, with the process
    variables crossed with it or added to it. Learn has the fit (the equation, the
    coefficients, the ANOVA and the residuals), the best blend with the setting of each process
    variable, the response over the blends at a setting of the process you choose, and What if.
    The settings for a target and several responses balanced are not yet offered for it.

Also:

- **A design you have already.** The runs of a design the app did not make, such as one a
  book prints or a table of your own, are taken as they are and analyzed.
  - *Details:* "Runs as given", in their order and their own units. The app analyzes them
    with the largest model they estimate in full. Runs that form a regular two-level fraction
    state its resolution and defining relation.
- **One factor on its own.** Two or more levels compared, with enough runs for a real
  difference to be found.
  - *Details:* Sized by the power of the test.
- **Options to add.** Runs at the center, repeats of every run (up to 10), and runs grouped
  into blocks such as days or batches (up to 8).
  - *Details:* Also the model an optimal design is made for, and the number of runs where the
    design takes one.
- **A fair run order.** The runs come in a random order, so that a drift during the day is
  not taken for an effect.
  - *Details:* From a seed of the study's own, named in the report and the code.
- **What you are getting.** For each design the app says how many runs it takes, how many are
  spare, and which effects it cannot tell apart.
  [Show me](https://factori.al/?book=bioreactor-half-fraction&show=design-summary)
  - *Details:* Its runs and spare runs, its resolution and defining relation, its aliases, and
    what its blocks take.

### Plan a study

*From what you want to learn to a run sheet, with the trade-offs said.*

- **Start from the question.** Say what you measure (its name, its units, and a goal: maximize,
  minimize, hit a target, or just learn), what might change it, and what you want to learn.
  [Show me](https://factori.al/?example=worked&show=response-card)
  - *Details:* Design reads the question back as one sentence over the form: "Find the settings
    of Temperature, Pressure and Flow that give the highest Yield." With no goal it reads
    "Learn how ... change Yield", and a mixture's settings are a blend.
- **Say that the factors are the parts of a recipe.** Over the factors, one choice says what
  they are: settings, each set on its own, or a mixture/recipe, whose parts are fractions that add up
  to 1.0. A recipe gets a mixture design.
  - *Details:* The mixture design is the one that fits what is typed: the simplex lattice with
    no bound typed, extreme vertices with a bound on a part, and the design with process
    variables when a factor's range is no proportion, such as a temperature. The list of design
    types offers the others, and the choice follows a design taken from that list. Back at
    settings, the design the study had comes back. A recipe's form speaks of components: each row
    is a component, with no switch for a category (a row that is categorical keeps its switch, to
    undo it), the button adds a component, and the aims of factors with ranges are not listed,
    since a mixture's design sets its model.
- **The ladder: start small and add runs.** For two to five numeric factors, the designs are
  steps on one line: half the corners, every corner, center points, then axial points. Each
  step says its runs, the runs it adds, and what they let you learn. Press one to plan it.
  - *Details:* For three factors the steps are 4, 8, 11 and 17 runs. Each step holds the
    runs of the one before; the last is a face-centered central composite design. A press
    sets the design and the aim. Two factors have no half. A categorical factor, a mixture,
    or six factors or more keep the list of designs.
- **Do a practice round first.** One press in Design makes the run sheet, fills it with
  results the app makes up from a process whose true behavior is known, and opens Learn on
  them. You see what the plan can and cannot tell you before a run is spent.
  - *Details:* Learn says it is a practice round and that no run has been made. One press
    clears the made-up results and leads to the run sheet, for the real ones. A result you
    type ends the note.
- **Say what you know already, if you like.** The typical value, how much results vary from
  run to run, and the smallest change worth finding. The app then says how likely each
  design is to find that change.
  - *Details:* They give each design's power.
- **Up to 5 responses.** Each has its own units and goal.
- **A measured amount, pass and fail, or a count.** Each response says what kind of result
  it is. A pass and fail result asks how many units each run tests, in place of units; a
  count is of events such as defects.
  - *Details:* From 1 to 100,000 units tested in each run. What you know already is asked
    of a measured amount only. Practice results are simulated as measured amounts, so a
    study with a pass and fail result or a count has none.
- **Numbers and categories.** A factor can be a number, such as a temperature, or a
  category, such as a supplier. A categorical factor has 2 to 8 levels of any text, shown as
  chips to type, paste, remove and reorder.
- **Four aims to choose from.** Find which factors matter; see how they act together; see
  where an effect curves; or map the whole response to find its best point.
- **The designs that fit your question.** As you type, the app makes every design that fits and
  lists each with its runs and what it stands out for. It suggests one and says why. A design
  left out says why. [Show me](https://factori.al/?example=worked&show=step-plan)
  - *Details:* Each is listed with its runs, spare runs and power. The app picks the fewest
    runs that leave three or more spare.
- **A long search waits for you.** A design that takes time to find says how long, up to
  about 2 minutes, and starts when you ask for it. You can stop it.
  - *Details:* An optimal design whose search is expected to take 5 seconds or more. The time
    follows the size of its model and the number of factors, not the number of runs, and the
    device: the comparison of designs times its searches, and on a device slower than the one
    the times were measured on, the waits say how long they take on this device.
- **Compare designs side by side.** What each design costs in runs and what it gives in
  precision. A switch sets a design aside.
  - *Details:* Nine measures of each design (precision of the coefficients and of the
    predictions, correlation between terms, power), fraction-of-design-space curves on one
    chart, and a correlation map of each design. A categorical factor of two levels has no
    square, and the predictions are made at its two levels only. With a categorical factor of
    three levels or more, the designs are listed with their runs, spare runs and power only; the
    power is for the change worth finding between the two levels where it is the hardest to find.
- **What each factor can be set to.** A pressure cannot go below zero, nor a fraction past 1.
  Type a factor's lowest or highest possible setting under the factors, and the path of
  steepest ascent stops before it, and the next study's ranges stay inside it: a range
  centered on a run near it is cut there, and the page says so.
  - *Details:* Optional, for each numeric factor; the study's range lies inside it. A design
    whose runs pass it, as a rotatable design's axial runs can, names those runs. A study
    with a possible range is saved in study format 15.
- **Settings that cannot be run.** Say which combinations are out of bounds, such as a high
  pressure at a high temperature, and the app plans around them. It says what each limit
  rules out and how much of the ranges is left, and draws the settings that can be run.
  - *Details:* Up to 8 inequalities in the factors' own units, such as `T + 25*P <= 250`, in
    a study of up to 40 factors. A limit can also be proposed from the corners you mark
    as not runnable, in up to 8 numeric factors. The picture is
    drawn for each pair of factors. A limit on numeric factors holds at every level of a
    categorical factor beside them. Two factors typed as adding up to a total, `A + B = 100`,
    are one factor: the app says which to leave out. A mixture's limits are straight in the
    components' proportions, such as `A + B <= 0.6`: the panel says what each rules out of the
    blends the bounds allow, and how far each component's range of proportions is narrowed.
    Extreme vertices keep to them; the simplex designs and a mixture with process variables take
    none.
- **A limit for one level.** A raw material that can only be dosed up to 1.5 %, or a catalyst
  that cannot run above a temperature: a limit that holds at one level of a categorical
  factor and not at the others. It is built from five choices, not typed. Ranges that do not
  overlap from level to level are two such limits.
  - *Details:* For the three optimal designs. The panel, its picture and its corners are
    shown for one combination of levels at a time, which the reader picks. Learn keeps to the
    limit of the level it chooses: the best settings, a target, a specification, the
    trade-offs and the settings tried in What if. Two levels that are never run together are
    typed, as `not (A == 'x' and B == 'y')`. A comparison of designs scores them over the
    whole ranges when a study has such a limit.
- **A factor that is hard to change.** An oven's temperature, or a tank's fill: tick the
  factor, and the design sets it once for a group of runs, a whole plot, and not afresh for
  every run. The run sheet lists the runs one whole plot after another, and Learn judges
  each term against the spread it meets, so the factor does not look more certain than it is.
  - *Details:* A split-plot design, for the three optimal designs, with limits on the settings
    if the study has any, and no blocks. Learn fits the spread from whole plot to whole plot and from run
    to run (REML) for the coefficients' errors and p-values. In place of the ANOVA table and
    the lack-of-fit test, which have one error, a table tests each term against its own
    spread, a factor of several levels as one term (Satterthwaite's degrees of freedom). The charts of the
    coefficients, their effects and verdicts, and the Python code that draws them, use this fit; the other charts,
    the best settings and the predictions come from the ordinary fit, which takes each run as set up afresh. The page
    says so beside each prediction: it can differ from what the equation gives, and its intervals leave out how far one
    group of runs differs from another (the chance, under the windows; nothing of either with no run left for the
    noise). Whether any term is larger than the noise, and whether the way to a next study moves a factor by what may
    be noise, are judged by the split-plot fit, as the findings are. Learn adds no runs to such a design, and practice results
    have no spread between whole plots. A study with such a factor is saved in study
    format 11.
- **Know what your runs can tell apart.** Before a run is made, the app names the effects that
  these runs cannot separate from each other.
  [Show me](https://factori.al/?book=bioreactor-half-fraction&show=correlation)
  - *Details:* A correlation map of the study's own runs, with sentences that name each
    aliased or correlated pair of terms. The map runs from -1 to +1: blue for two terms that
    move opposite ways, red for two that move together, and the color of the page for
    neither, with a key beside it. A run marked as failed is left out of it, as of every fit.
- **Experiments like yours.** The plan beside what others in your field have published.
- **Room for a large study.** Up to 40 factors.
  - *Details:* Interactions are modeled for up to 12.
- **Rename freely.** A new name or unit for a factor or response reaches the run sheet, the
  equations, the charts and the code, without making the runs again.

## Run

### Run it

*A run sheet to fill in: type, paste or upload your results.*

- **A run sheet in the order to run it.** It has a column for each response, and its columns
  sort. Over the names, the factors and the responses in groups; under them, each factor's
  range and each response's goal in words. [Show me](https://factori.al/?example=worked&show=step-run)
  - *Details:* The order is the randomized one. A response's goal is the window typed for it,
    else its acceptable range in the balance, else the way its goal points: highest, lowest, or
    a target.
- **A result of each kind.** A pass and fail result takes how many of the units passed: "18",
  "18 of 20" or "18/20", or "pass" and "fail" where each run tests one unit. A count takes a
  whole number of 0 or more. A result that cannot be one is marked, and the status line says
  what its box takes.
  - *Details:* A comma marks thousands: "99,000". Pasted results are read the same way. A line
    that holds one that cannot be is named, and nothing is pasted.
- **How each run is made, in your words.** An optional box over the run sheet takes the
  procedure for a run. It is kept with the study, goes with its file and its link, and is
  printed over the run sheet in the report.
  - *Details:* Up to 2,000 characters. A study that has one opens with the box open, for
    whoever makes the runs. The workbook has it on a sheet of its own and reads it back. In a
    locker, a procedure written, changed or cleared in one browser reaches the others, as a
    result does; one changed in two browsers keeps the one that reached the locker first. When
    the procedure that comes does not hold the one in a browser whole, that browser shows the
    words it had, to copy back.
- **Each result against its goal.** A result that misses its goal has a dagger, in red. The best
  run so far is in bold, with "best so far".
  - *Details:* The best run so far is the one What if's headline names. The dagger is said to a
    screen reader as "misses its goal".
- **Type, paste or upload your results.** A block pasted from a spreadsheet fills the sheet,
  and a workbook filled in elsewhere is read back.
  - *Details:* A pasted block is matched by run number when it has one, with decimal commas
    read. The workbook is an .xlsx file.
- **No need to wait for every run.** The app analyzes the runs that have a result.
  - *Details:* Once every run has its result, Run says so at its top, with the way to Learn.
- **Your results do not leave the page without a question.** Making the run sheet again keeps
  the sheet and its results when the design is unchanged. When the design has changed, the
  app asks first: a new run sheet is a new study, and this one stays in Your studies.
  - *Details:* Practice results are made again without a question, and simulating fills only
    the runs that have no result of your own.
- **One run at a time.** A card on Run shows the run to make now: its settings in large type,
  a box for its result, and "Next run". It is open at first on a phone, for work at the
  bench; the whole run sheet stays under it.
  - *Details:* The card opens at the first run still to make. Its boxes are the run sheet's
    own. The app remembers whether you left it open.
- **A run that failed.** Tick "This run failed" on the card. The run stays on the run sheet,
  marked, with no result. The fit goes without it, and the next step does not wait for it.
  Learn names it apart from the runs still to make, and proposes a limit on the settings that
  rules out the runs that failed and keeps every run that gave a result. "Add this limit" adds
  it to your limits in Plan, with a note of the runs that failed. The runs Learn then adds keep
  to it.
  - *Details:* The count of runs goes without it too. Untick it to make the run again. The
    limit is a straight line in the numeric factors. Where none separates the two groups (a
    run that failed lies between runs that did not), Learn says so, and you type a limit in
    Plan. The limit goes on the run sheet too, so the plan does not show as out of date.
    "Show Python code" under it gives the process-improve code that proposes the same limit,
    after the code of the design and the results.
- **A run that left the plan.** Press a setting on the run sheet and type the setting the run
  was really made at. The model is fitted on it, and the sheet says which runs left the plan.
  - *Details:* For numeric factors; a mixture's proportions and a categorical factor's level
    stay as planned. The planned setting is kept with the study, and one press puts every
    run back on the plan. A study with such a run is saved in study format 10.
- **A run you made at other settings.** An exploratory run made before the design, or any run
  made beside it, joins the run sheet: type the settings it was made at under the sheet, then
  its result. The model is fitted on it with the design's runs, or, in a study run in blocks,
  gives it a block of its own.
  - *Details:* "Add a run you made at other settings", under the run sheet: a box for each
    numeric factor and a choice of level for a categorical one. The run may lie outside a
    factor's range. The study is then one of runs as given, and keeps its model: the run is
    one more to estimate it from and to judge the noise by. In a study run in blocks it is
    neither: the run is a block of its own, whose shift is fitted to it alone, so it changes no
    effect and does not help to judge the noise. It moves every prediction, which is for the
    average block, by its result minus the prediction there without it, divided by the number of
    blocks. The page says so beside the boxes, and with the predictions once the result is in.
    The same holds for one run added from a model of every run. Not for a mixture, nor for a
    design with a factor that is hard to change.
- **Practice before you spend a run.** Simulated results from a process whose true behavior is
  known, to see whether the analysis finds it. You set the noise, simulate again for new noise,
  and show the true process when you want it.
  [Show me](https://factori.al/?example=worked&show=panel-simulate)
  - *Details:* The tabs to enter or to simulate results are one fold, "Enter or simulate
    results": open while runs wait for a result, and closed when a study opens with every
    result in, so its run sheet comes sooner. Six processes with a known true model: A typical
    process, Main effects only, An interaction, A maximum inside the ranges, Nothing active,
    and A random process. Each takes a study of one factor too. A mixture
    has one of its own (a synergy and an antagonism).
- **A whole curve as a result.** A response that is a curve at each run, such as a spectrum
  or a color over time, pasted under the run sheet.
  - *Details:* "My measured response is a curve", under the response in the brief, says so before
    the design is made, beside a small picture of three runs' noisy curves, one color per run. Opening it opens the box for the curves under the run sheet once the design
    is made. A predicted curve's bands rest on 200 bootstrap replicates, and on 1,000 at a
    significance level of 0.01, where the refit takes about twice as long. Runs made in whole plots are
    kept together in them, so the bands are as wide as the few plots call for; for plot rows that cross
    plot columns, a note says that they are not.
- **Runs added later join the run sheet.** They are a block of their own, and confirmation runs
  go at its end.
- **A changed plan is flagged.** The run sheet is marked as out of date, with one button to
  make the new one and one to put the design back.
- **What if, over the runs.** Once there are results, the run sheet holds a row for each
  response, over the runs: in each factor's column a small picture of what that factor does to
  that response, the others where the What-if row sets them. Under them, the What-if row, a run
  you have not made: a box and a slider for each factor, a button for each level, and each
  response's prediction in its own column. Beside each response, its prediction against its
  goal, drawn and said in a word: inside, likely inside, probably outside or outside. Settings
  can be kept with the study under a name. [Show me](https://factori.al/?example=worked&show=design-table)
  - *Details:* Two lines lead the run sheet: the best run so far, with its results and how many
    goals it met, and how many goals the What-if row's settings meet or likely meet. A
    response's goal is the window typed for it, else its acceptable range in the balance:
    at least its low end to maximize, at most its high end to minimize. The word reads the
    prediction interval for one new run against the goal shaded: "inside" or "outside"
    when all of it is, else "likely inside" only when a new run is at least as likely to be
    inside the goal as not, by its t distribution. Each picture has the
    confidence band, and its line is dashed where the settings lie beyond the runs; a
    response's pictures share one scale, said beside its name, and it holds still while you
    drag. A factor with levels has a dot for each, the level set filled. Buttons set the
    What-if row to where it starts (the best for every goal, or the best settings), the best
    run so far, or the middle of the ranges. The prediction, both intervals and the leverage
    are a press away, under the run sheet. On a phone the run sheet scrolls sideways, the names
    of its rows held in place. Learn has a link to the What-if row. The Python gives the
    profiles of the response Learn shows.
- **What if, for a blend.** A mixture has the What-if row too: a box and a slider for each
  component. Move one, and the others share what is left as they shared it before, so the
  proportions still sum to 1 and each stays inside its bounds. Its picture is the response
  as that component moves that way, its Cox direction.
  - *Details:* The row starts at the best blend when there is one, else at each component's
    lower bound with the rest shared by the room each has above it. A process variable beside
    the blend moves alone, as a factor with a range does. The Python shown predicts the blend
    with its proportions as they are, as its model was fitted.
- **A map beside the run sheet.** The response over two factors, with the others where the
  What-if row has them. Press or drag on it to set both factors at once. It marks where the
  row is, stars the best settings, and fades where the settings lie beyond the runs.
  - *Details:* On a wide screen the map is beside the run sheet, in view with the What-if row it
    sets, and it stays in view as the runs scroll past; on a narrower one it is under the run
    sheet. The two factors are those you gave the response surface among the charts, else the
    first two numeric ones.
    The star is drawn when the map passes through the best settings. On a phone a tap sets
    both factors, and an up or down swipe still scrolls the page. Its window shows the Python
    code that draws the same surface.
- **Detach the map.** A press on Detach floats the map over the page. Drag it by its heading to
  where you want it, and drag its corner to the size you want. It floats over Design, Run,
  Learn and Next alike. Put back returns it to its place.
  - *Details:* The floating map stays where it is as the page scrolls, inside the window and
    under the study's bar, and a press or a drag on it still sets both factors. Under its
    chart it says what the What-if row predicts at the two factors' settings, so it reads
    alone on a stage where the row is out of sight. Its chart is
    drawn again to the size it is given. From the keyboard, the arrow keys on Move move it and
    on its corner resize it. The browser keeps where it floated and its size: it floats there
    on the next visit, or at the next press of Detach. The run sheet takes the page's whole
    width while the map floats.
- **A prediction as 20 runs.** On each response's goal, 20 runs you might get at those
  settings, each as likely as the next. A run inside the goal is filled, and one outside it
  is a ring.
  - *Details:* The least and the greatest of the 20 are the two ends of the 95% prediction
    interval drawn under them. A study judged at 0.10 has 10 runs there, and one at 0.01 has 100. A model with no run left to estimate the noise has no runs
    to draw, and its goal is judged by the prediction alone.
- **Kept settings, side by side.** Settings kept under a name sit in one table: a row each,
  with every factor's setting and every response as predicted there, over its
  prediction interval.
  - *Details:* A row puts its settings back in the What-if row, which then gives every number of
    them, adds confirmation runs there, or is deleted. Settings past a limit, or outside a
    range edited since, say so in their row. The report holds the table.

## Learn

### Understand the results

*What matters, by how much, the best settings, and what to run next.*

#### What the results say

- **The answer first.** Learn opens with where to run and what to expect there: "Run at
  these settings", then a line for each setting (Temperature 200 degC, Pressure 1 bar, Flow
  18.04 L/min), then "The model predicts the highest Yield there: 68.25% (95% confidence
  interval for the mean: 66.17 to 70.33%)." The evidence follows it.
  [Show me](https://factori.al/?example=worked&show=answer)
  - *Details:* Each setting's line has its factor, its value with its units and, for a
    numeric factor, where the value sits in its range: a line from the low end to the high,
    with the setting as a point on it. Where the answer is narrow, as on a phone, the line is
    drawn without its two ends' numbers. A long name or label wraps, so no line runs past the
    answer; the findings and the list of terms under it break a long name too, so Learn does not
    scroll sideways on a phone. For two or three numeric factors the settings
    are also a filled point on a square or a cube, among a ring for each setting already
    run. A blend's answer is "Use this blend", a line for each component, and then each
    process setting. Under the answer, "Try other settings" goes to the What-if row, over
    the runs in Run. The numbers are those of the best settings further down. With no goal
    to reach, the answer is the factor that matters most. The report opens with the same
    answer.
- **How the answer was found.** Under the answer, for a reader who asks why to trust it:
  the search uses the whole fitted model and keeps to the ranges and limits set; no language
  model writes the sentences, so the same results give the same words; the method is
  validated against books and papers; and Python code gives the same numbers.
  - *Details:* It is closed until it is asked for, and it leads to the page on accuracy and
    to the Python code of the best settings. The report leaves it out.
- **Checks of the answer.** Under it, whether to rely on it: the fit, unusual runs,
  whether the repeated runs agree with the model, and whether the settings are within reach
  of the runs. Each says its verdict and opens to a sentence and its statistic.
  [Show me](https://factori.al/?example=worked&show=checks)
  - *Details:* A check to look at is open already. What the runs cannot tell is said so: a
    model that uses every run, a study with no repeated runs, or results that the model fits
    exactly, such as numbers worked out from a formula. Those leave no noise to judge by, so
    Learn then gives no standard error, interval or p-value made from it, and says why, and
    Next asks for runs made again. Where one factor's levels agree so, the tests that count
    orders and ranks stand. The fit is a check to look
    at when the model's predictions change over the runs by less than 4 times their average
    standard error (the adequate precision): too little to trust the shape of the surface,
    or a best setting taken from it, even where one effect stands out. A study of a blend
    has no check of its fit yet. Each check leads to
    its evidence on the page, and the report holds them all open.
- **A model for pass and fail results and counts.** Learn fits a pass and fail result by a
  binomial generalized linear model, and a count by a Poisson one, on the factors in coded
  units. It says which factor matters most, in the chance that a unit passes or in the mean
  count: "T matters most: raising T from 150 to 200 degC raises the chance that a unit passes
  from 59% to 89%, with the other factors at their middle." It shows each coefficient with
  its odds ratio or rate ratio, and each run's fitted chance or mean.
  - *Details:* The fold gives the model on the logit or log scale, the deviance, and
    Pearson's χ², which says when the runs vary more than the model expects. Results that
    separate, so that the model fits a chance of exactly 0% or 100% or a mean count of 0, are
    refused and the runs named. Not yet offered for such a response: best settings, a simpler
    model, What if, the balance of several responses, the charts, the next step, a transform, a
    mixture, or a design whose runs come in plots.
- **The findings in sentences, each beside its picture.** Which factor matters most and by
  how much in its own units, which effects are real, which terms these runs do
  not tell from the noise at the study's significance level, which effects depend on
  another factor, where the response curves, how well the model fits, and which runs to look at again. A small picture stands before the words it shows: a
  slope for a factor's own effect, a curve where the response curves, two lines for a pair
  of factors that act together.
  [Show me](https://factori.al/?example=worked&show=analysis)
  - *Details:* The pictures share one scale, so a steeper line is a larger effect. Each is
    drawn from the fitted coefficients over the ranges you set, and is said in words to a
    reader who does not see it. "Show the numbers" puts each finding's coefficient, its
    interval and its p-value under it. The report holds the pictures too.
- **Each effect against the change worth finding.** With the smallest change worth finding in
  the brief, each effect has a verdict: Matters, Too small to matter, or Cannot tell yet. The
  findings name the effects that have each, and the table of the coefficients has a column for
  it.
  - *Details:* The verdict reads the effect's interval in the response's units over its
    factors' ranges, not its p-value: Matters when the whole interval is past the change, Too
    small to matter when all of it is within the change, and Cannot tell yet when it holds
    changes on both sides of it, which more runs would settle. "Show the numbers" puts each
    effect and its interval under the verdict. The coefficients' Effects view says each verdict
    where the pointer rests on a bar, and its Python code computes them. A fit that uses every
    run has no interval and so no verdict; nor has a fit on a transform's scale, a mixture, a
    block, or a factor of three levels or more. Without a smallest change worth finding,
    Learn is as it was.
- **Choose how much the model holds.** As designed, the factors on their own, the factors
  and how pairs of them act together, or curves as well.
  - *Details:* As designed, main effects, main effects and two-factor interactions, or the
    full quadratic. The list says "Your terms" while the model is one you built term by
    term.
- **The model and its tables, a press away.** The equation, the fit, the table of the
  effects, the analysis of variance and each run are under one heading, "For the
  statistician". Learn reads in sentences until you open it.
  - *Details:* The heading stays as you leave it, open or closed, for the next fit and the
    next visit. The report holds every table either way.
- **From the model to the runs it was fitted on.** Under the equation, a link goes to the run
  sheet in standard order (Yates's order), with each run's settings and results, to check a
  number by hand.
- **Yates's algorithm, to check the effects by hand.** For a two-level full factorial, "For the
  statistician" holds Yates's table: the runs at the corners in standard order, each pass's
  column of sums and differences, and each effect with its estimate and sum of squares.
  - *Details:* A corner run more than once enters as the average of its runs; center runs and
    other runs not at a corner are left out, and the table says how many. The last line is the
    check: each column's sum of squares is twice the one before. A fraction, a design with a
    factor at three levels or more, or a study with a corner still to run has no table. The
    Python shown for the analysis ends with `yates_table` on the same runs.
- **The model as terms to press.** Under "For the statistician", every term the model may
  hold is there, with the model's own ticked. One press takes a term out or puts it in, and
  the answer, its checks and the findings follow.
  - *Details:* Main effects, interactions of up to three factors, and squares. A term put in
    brings the main effects it is made of; a term taken out takes nothing with it, so a
    factor nested in another can be written. Terms the design cannot tell apart are one
    term, written "A·B = C·D". "As designed" goes back to the design's own model, and "Keep
    the clear terms" fits the terms the results support at once. A model that cannot be
    fitted keeps its terms on show, so a term can be put back.
- **The size of each effect, and how sure it is.** A table of the effects, the surest
  first. With simulated results each stands beside its true value.
  - *Details:* Coefficients with their intervals and p-values, ordered by p-value.
- **How well the model fits.** The app also says whether repeated runs show that it misses
  something.
  - *Details:* Analysis of variance, a lack-of-fit test when runs are repeated, R², adjusted
    R², predicted R² and the residual degrees of freedom.
- **Results that span a wide range.** When the results call for it, the app offers to
  analyze the log, the square root or the inverse of the response, and gives its answers in
  the response's own units.
  - *Details:* The response as measured, or its log, square root or inverse. Box-Cox's
    interval offers the transform, when the model leaves two residual degrees of freedom or more.
    An answer put back in the response's own units is its median there, not its mean, and its
    confidence interval is said to be for the median. An average of confirmation runs is taken
    on the model's scale and put back, and the page says so.
- **Effects that cannot be told apart are shown as one.** Neither is given the credit alone.
  - *Details:* Aliased terms are estimated once, as their chain (`T + P·F`).
- **A design with no spare runs is still judged.**
  [Show me](https://factori.al/?book=saturated-screening&show=analysis)
  - *Details:* Saturated designs are judged with Lenth's method.
- **Days and batches are allowed for.** A difference between blocks is taken out before the
  factors are judged. [Show me](https://factori.al/?book=side-product&show=analysis)
  - *Details:* Blocks are fitted as a fixed effect. A term the blocks take is left out, with
    a note. One that only the center runs tell from the blocks is left out too: the note says
    so, and the predictions and the best settings have it beside them. A prediction is for the
    average block, and its interval leaves out how far blocks differ: the page says so beside
    each one, and where it judges confirmation runs, which are made on a day of their own. Under
    the windows, which give a chance and no interval, it says the same of the chance.
- **Categories of three levels or more.** Each level is compared, and the factor is judged
  as a whole.
  - *Details:* Fitted as a contrast for each level and tested as one source. A factor nested
    in another is fitted within it.
- **A warning when effects overlap.** When two effects move together in your runs, the app
  says that neither is known well.
  - *Details:* Each coefficient's variance inflation factor, with a note when one is above 5.

#### Checking the fit

- **Each run, as the model sees it.** What the model expected of each run, and how far the
  result was from it. An unusual run is marked.
  - *Details:* Fitted value, residual, leverage and Cook's distance. A run is marked by the
    Bonferroni outlier test.
- **Set a doubtful run aside.** The model is fitted without it. The run keeps its result,
  and Learn, the report and the code all say it was left out. On the run sheet the result is
  struck through, and a button beside each result leaves it out of the fit, or puts it back.
- **Simplify the model.** The app proposes the terms worth keeping. Nothing is fitted until
  you accept, and the app then says the terms were picked from the same results. The offer
  stands with the terms not told from the noise, in what the results say. "Keep the
  clear terms", beside the model's terms, does the same in one press.
  - *Details:* Stepwise selection by AICc that keeps an interaction only with both its main
    effects.
- **How steady repeated runs are.** Where a setting was run more than once: its average and
  its spread.
  - *Details:* Mean, standard deviation, ln s and the signal-to-noise ratio at each setting,
    a response table, and the adjustment factor for a target.

#### One factor on its own

- **Two levels.** The difference between them and how sure it is, tested four ways.
  - *Details:* The difference and its interval; the t-test, Welch's t-test, a randomization
    test and Wilcoxon's rank-sum test.
- **Paired runs.** For example, before and after on the same unit.
  - *Details:* The paired t-test, a randomization test and Wilcoxon's signed-rank test.
- **Three levels or more.** Which levels differ from which, and from a reference level.
  - *Details:* One-way analysis of variance, Tukey's and Dunnett's intervals, Bartlett's test
    and the Kruskal-Wallis test.

#### Recipes (mixtures)

- **How the parts of a recipe act together.** Which parts help each other, which work
  against each other, and what each part does as its fraction grows.
  - *Details:* Scheffé models: linear, quadratic or special cubic blending, with the
    mixture's analysis of variance and each component's effect along its Cox direction.
- **The best blend.** It is searched for over the blends the bounds and the limits allow.
  - *Details:* With process variables, the blend and the setting of each process variable are
    found together. Learn says to blend the components and to run the blend at those settings,
    each in its own units, and whether a higher (or lower) response may lie past an end of a
    process variable's range. Each component is moved along its Cox direction and each process
    variable alone, to say how tightly to hold it. The confirmation runs are at the blend as it
    is weighed out and at the process settings. With limits, the blend as weighed out keeps to
    them, a step across one is not offered as runnable, and Learn names the limits the best blend
    is on.

#### From the results to a decision

- **One card answers where to run.** You choose what the settings are for: the best for your
  goal, a target to hit, or a window to stay in. That goal's settings are found under the
  choice, and a link goes to the What-if row, over the runs in Run, to try any settings.
  [Show me](https://factori.al/?example=worked&show=where)
  - *Details:* A goal is offered when the study has what it needs: a response with no goal
    has no best settings. A link to a part of a goal chooses that goal. The report holds
    every goal's part, whichever is on show.
- **The best settings for your goal.** They are inside the ranges and the limits, with what to
  expect there and how far a single run may fall from it. The app warns when the answer leans
  on the model beyond the runs, and says how tightly to hold each factor.
  [Show me](https://factori.al/?example=worked&show=best)
  - *Details:* The prediction with its confidence and prediction intervals.
- **More than one goal at once.** With two or more responses, the settings that serve them
  best together. You set each response's acceptable range and its importance, and a picture
  shows where every response is acceptable.
  - *Details:* The settings of the best overall desirability, with each response's
    acceptable range, importance and shape to edit. A response can be counted smoothly, on a
    curve that never reaches 0 (0.37 at the end of its range to stay clear of, less beyond
    it): outside its acceptable range it lowers the overall desirability and does not rule
    the settings out. For a mixture of four components or more
    the picture is over three of them, the others held at the balanced blend.
- **What one goal costs another.** A chart puts one response against another, with thousands
  of settings tried on the models: you see how much of one must be given up for the other.
  Color the points by a third response, type a limit on any response to keep only the
  settings that meet it, and press a point to choose its settings.
  - *Details:* 2,000 settings drawn evenly from the ranges the limits allow, each categorical
    factor at the balanced settings' level, or at another level you pick above the chart, which
    then has no star for the balanced settings. A line joins the settings no other betters on
    both responses; a paler point is further from the runs than any run lies, by its leverage.
    Settings chosen move the what-if panel there and can be tested with confirmation runs.
    Other bests of the search within 5% of the balanced settings' overall desirability are
    listed. A mixture's chart is of 2,000 blends drawn evenly from those its bounds allow; where
    the bounds leave no blend far from the balanced one, the page says that it lists none for that.
    The chart shows its Python, but a mixture's. The study keeps the chart's axes, color, limits,
    levels and the settings chosen, in study format 14, and the report holds the chart and
    the settings chosen.
- **A target curve.** For a curve response, the settings whose predicted curve comes closest.
- **Settings that give a target.** Type what a response should be, or what several should
  be, or pick a run to match. The app runs the models backwards and gives the settings, with
  each response's target beside what the models predict there.
  [Show me](https://factori.al/?example=worked&show=target)
  - *Details:* 20,000 settings tried on the models, inside the limits and at every
    combination of the categorical factors' levels, up to 400 of them. Settings give a target when the response is predicted within 2% of
    the range of its results from it. Of those, the answer is the one nearest the center of
    the ranges, moved by least squares to meet the targets exactly where the models can. The
    app says when no setting gives the targets, and when the settings lie beyond the runs. A
    chart draws each response's line of settings over two factors of your choice, with the
    runs. The settings go to the what-if panel, or are tested with confirmation runs. One
    factor can be solved for from the others, with the settings around it at which the
    confidence interval of the prediction still holds the target; a button sets the factor
    there under What if. The section and its chart show their Python. The targets typed are
    kept with the study, in this browser, in its link and in its file; the settings are found
    again when it opens. The report holds the settings, the chart and the factor solved for.
    For a mixture the answer is a blend: 20,000 blends drawn evenly from those the bounds
    allow, the one nearest their middle that gives the targets, each component's proportion
    with where it lies between its bounds, and the blend weighed out for confirmation runs.
    Three components are drawn over their triangle; four or more over three of them, the
    others held at the blend found. A mixture has no factor to solve for
    alone. Its section shows its Python.
- **Settings that meet a specification.** Type the window a response must fall in, or the
  windows of several, either end or both. The app says what fraction of the settings the models
  put inside every window, and how surely one new run there meets them.
  [Show me](https://factori.al/?example=worked&show=window)
  - *Details:* 20,000 settings judged inside the limits, with the library's
    `feasible_region`. The chance that one new run meets a window is the fraction of its
    predictive distribution inside it, Student's t about the prediction by the standard
    error of a new observation. With several windows the chances are joined with the
    correlation of the fits' residuals, since responses measured on one run often miss
    together, when the runs leave five or more past the largest model's terms, and the
    doubt in that correlation, from so few runs, is averaged over; with fewer
    they are multiplied, as for independent errors. The app gives the fraction of
    the settings at which that chance is 50% or more and 90% or more, and the settings at
    which it is highest, which go to the what-if panel or get confirmation runs. A chart
    shades the settings that meet the windows over two factors of your choice, the others
    where What if has them, with a line for each chance and the runs. A study with a
    categorical factor is judged at the level What if has, and a table beside it gives the
    fraction and the highest chance at each of the other levels: at up to 48 combinations of
    levels, with a note when a study has more. No chance is given
    when the fit leaves no run to estimate the noise. The section and its chart show their
    Python. The windows typed are kept with the study, as the targets are, and the report
    holds what they gave and the chart. For a mixture the fraction and the chances are of the
    blends the bounds allow, and the surest blend is given, with confirmation runs at it.
    Three components are drawn over their triangle, four or more over three of them with the
    others held at the surest blend: the blends that meet the windows shaded,
    a line for each chance reached, and a star at the surest blend. Its section shows its
    Python: the blends are drawn from the region the bounds allow.
- **Check the answer.** One button adds three confirmation runs at the settings found, and the
  app judges them when their results are in: an average inside its prediction interval agrees
  with the model, and one outside says the model misses something there, or the miss is chance.
  [Show me](https://factori.al/?example=worked&show=confirm)

#### Data you have already

- **Analyze data you have.** Paste a table, or open a .csv or .xlsx file, of an experiment
  run elsewhere or of a process's records. The app guesses the factors and the responses,
  reads units from the headings, and lets you correct it. It then says which factors moved
  together and what unplanned runs cannot show.
  - *Details:* Text is split at the mark that splits every line, the headings included, into the
    same number of cells: a tab, a semicolon, a comma or a bar. When several do, it is the one that
    leaves the most cells numbers, and a bar only where it makes the most columns, as a bar is
    typed inside a cell too (10|20). So a table whose numbers have a decimal comma is read as it
    stands when a tab or a semicolon is between them, or a bar, unless the commas too split every
    line into the same number of cells, and into as many as the bars or more.
    In such a table a column's own numbers show its decimal mark: beside 980.5 the cell 1,240 is
    1240, and beside 950,25 it is 1.24 and the cell 1.050 is 1050. The cells 1,234,567 and
    1,050.5 are numbers too, and 1.050,5 is 1050.5. When its numbers do not show the mark, 1,050
    is read as 1.05, and what another column shows is told and decides nothing. The list and the
    study's notes name each cell read with its thousands apart, each cell such as 1,050 in a
    column that does not show the mark, and each such as 1.050 there when the table has a decimal
    comma, with how it was read, for you to check.
    Two different numbers that name a block, a plot or a level stay two: runs of the days
    20261201 and 20261202 are in two blocks. A whole number keeps all its digits,
    also where 17 are too many for a number to hold, and a decimal its first 15. As a result or a
    setting such a whole number is a number, to the nearest that can be held; two levels of a
    factor that differ only past that are refused, as a spreadsheet would make them one: put a letter before each. A block column with one
    value in every run makes no blocks, and the study's notes say so.
    A column headed Run order is guessed as the order the runs were made in. The run sheet lists
    the runs in that order, with their results, so the chart of the residuals in the order the
    runs were made shows a drift however the table was sorted. Gaps in the numbers do not matter.
    An order that starts again in each block is yours to choose, and takes the blocks one after
    the other. Two runs with one place are refused. A column headed Run or Order whose numbers do
    not follow the rows is left out, and the list and the study's notes ask you whether it is the
    run order. A column headed Run order that holds text, a date or a blank is left out, and the
    list and the notes say why; number the runs in the order they were made to use it. The notes
    then say that the order made is not known. With no such column, the runs are in the table's
    order, which the notes say the app takes as the order they were made in.
- **Bring a design from JMP, Minitab, Design-Expert or MODDE.** Export it as .csv or .xlsx and
  open it here. The app knows each program by the columns it writes, says which program it was,
  takes the runs in the order its run order column gives, and leaves out the columns that only
  number and code the runs (Minitab's StdOrder, CenterPt or PtType; JMP's Pattern;
  Design-Expert's Std Order and point types; MODDE's Exp No, Exp Name and Incl/Excl). A column
  headed Block is kept as the runs' blocks.
  - *Details:* Design-Expert marks each factor with its letter ("A:Temp"), so every lettered
    column is a factor, named without its letter, and the rest are responses. Its workbook's
    lines of "Factor 1" above the headings and of units below them are read as such. Its column
    Run is the run order in the versions that head it so. Its Group
    column is the whole plot of a split-plot design. A design exported before it was run opens
    with its responses still to measure.
- **A split-plot experiment run elsewhere.** Mark the column that says which group of runs
  shared one setting of a factor that is hard to change, such as a batch of pulp split into
  samples, as the whole plot, and any column of replicates or days as the block. Learn then
  tests each term against the spread it meets, as commercial software and the textbooks do.
  - *Details:* The factors that keep one setting inside every whole plot are taken as hard to
    change. A whole plot lies inside one block: whole plots numbered afresh in each block are
    numbered apart. Columns headed Block or Whole plot are guessed so. The study is saved in
    study format 11, as a design the app makes with whole plots.
    Eleven split-plot designs of the catalog open the same way, each with its whole plots and
    blocks as the source prints them: Montgomery's tensile strength of paper gives Table 14.19.
- **Runs made in two kinds of plot.** Mark a split-split-plot experiment's whole plot and
  sub-plot, or a strip-plot experiment's plot row and plot column: batches made at one stage,
  each split across the runs of a later stage that treats several batches at once. Learn fits
  the spread between the plots of each kind and from run to run, and tests each term against
  the spread it meets.
  - *Details:* The factors that keep one setting inside every whole plot or plot row are taken
    as very hard to change, and those that keep one inside every sub-plot or plot column as
    hard to change. A sub-plot is numbered apart in each whole plot, and each kind of plot apart
    in each block. Plot rows and plot columns must cross: one that lies inside the other is
    refused. The import names a wrong mix of plot columns before it is pressed: a whole plot
    alone, with its sub-plot, or a plot row with its plot column. Columns headed Sub-plot, Plot
    row or Plot column are guessed so. The study is saved in study format 18. Goos and Jones's
    48 battery cells, in 16 lots and six curing cycles, give the book's three variances (12.88,
    12.62 and 16.72). Design makes no such design yet.
- **Compare with the published answer.** A study opened from the catalog lists each number
  its source prints beside the app's own, and whether they agree.

### See it: 17 charts

*Each opens large, saves as an image, and shows the Python code that draws it.*

#### The 17 charts

Ten charts come with the analysis. Seven more are one press away, under More charts.

- **Coefficients.** How large each effect is, and how sure. Every fit has it, and it switches
  to the book's Pareto plot, and to the effects in the response's own units.
  [Show me](https://factori.al/?example=worked&show=charts)
  - *Details:* The view "Effects" draws how far each term moves the response over the
    ranges: twice a coefficient, or the coefficient of a square. A band marks changes smaller
    than the one you said is worth finding, so an effect can be seen to be real and still too
    small to matter. A fit on a transform's scale, and a mixture, have no such view.
  ![](chart-pictures/coefficients.webp)
- **The runs at each level.** The results at each level, side by side, for a study of one
  factor.
  ![](chart-pictures/levels.webp)
- **Fitted response surface.** A map of the response over two factors of your choice, the
  others held at the best settings. A switch under it, 2D or 3D, draws it in three dimensions.
  ![](chart-pictures/contour.webp)
  - *Details:* Two boxes under the chart choose the two factors. They share one line with
    their words where the card has room, and take a line each where it has not. The caption
    says which two they are (the largest effects, or your choice) and leaves their names to
    the axes and the boxes. A legend over the plot, on one line down to a phone 360 px wide,
    names the runs and the star at the best settings, so a saved picture says what they are;
    the caption leaves them to it.
- **True response surface.** With simulated results: the true process, on the fitted
  surface's color scale.
  ![](chart-pictures/true_contour.webp)
- **Fitted response over the blends.** For a mixture of three components: the response at
  every blend. For four or more: over three of them you pick, at first the three that move
  the response most, the others held at the best blend once there is one.
  - *Details:* The three share what the held components leave, so the triangle reads in the
    recipe's own proportions; its caption names what is held. Its runs are not drawn, since a
    run is on that triangle only if it holds the others at the same fractions. For a mixture with
    process variables, a box for each process variable under the picture sets where the blends
    are drawn: at its best setting (the middle of its range until there is one), or at its
    low, middle or high value. The picture names the settings itself, so a saved picture and a
    report keep them. The runs drawn are those made at these settings, the star is there when
    the settings are the best ones, and the colors keep their meaning from one setting to the
    next, so changing a setting shows what the process does to the blends. The Cox directions
    are drawn at the same settings, which their axis names.
  ![](chart-pictures/ternary.webp)
- **True response over the blends.** For a mixture with simulated results.
  ![](chart-pictures/true_ternary.webp)
- **Fitted response along each Cox direction.** For a mixture of four components or more:
  what each part does as its fraction grows.
  ![](chart-pictures/cox.webp)
- **Residuals against fitted values.** What the model leaves unexplained, to see whether it
  misses a pattern. Every fit has it.
  ![](chart-pictures/residuals.webp)
- **Half-normal plot of the effects.** For a saturated two-level design: the effects that stand
  out from the noise. [Show me](https://factori.al/?book=saturated-screening&show=charts)
  ![](chart-pictures/half_normal.webp)
- **Each factor's effect on the prediction.** One line for each factor, with a confidence band.
  *More charts.*
  ![](chart-pictures/perturbation.webp)
- **Average result at each setting.** A panel for each factor, its runs drawn behind the
  averages, with the model's interval for the mean at each setting, the other factors averaged
  over the runs. A factor whose middle runs hold other factors' squares or interactions that its
  end runs do not is marked with an asterisk: a bend in its line need not be its own.
  *More charts.*
  ![](chart-pictures/main_effects.webp)
- **Interaction of the two factors.** Whether one factor's effect depends on the other.
  *More charts.*
  ![](chart-pictures/interaction.webp)
- **Residuals against the normal distribution.** *More charts.*
  ![](chart-pictures/normal_probability.webp)
- **Residuals in the order the runs were made.** To see a drift over time. *More charts.*
  ![](chart-pictures/residuals_order.webp)
  - *Details:* In a study of an imported table whose order made is not known, the chart is named
    "Residuals in the order of the table", and its caption, its axis and its Python code say so.
- **Where the predictions are least certain.** *More charts.*
  ![](chart-pictures/prediction_variance.webp)
- **Fitted response surface, in three dimensions.** The fitted response surface's other view,
  in the same card: a shape to turn. The app keeps the view you chose.
  ![](chart-pictures/surface_3d.webp)
- **Predictions at the corners.** A row of its own. *More charts.*
  ![](chart-pictures/cube.webp)

Also:

- **Other pictures.** The settings you can run; how the designs compare; which effects your
  runs can tell apart; how tightly to hold each factor; where every response is acceptable;
  and a predicted curve with its uncertainty.
  - *Details:* The settings for each pair of factors; the fraction-of-design-space curves and
    correlation maps of the designs compared; the correlation map of the study's runs; and a
    predicted curve with its bands.

#### Looking closely

- **Open any figure large.** Expand opens a figure over the page, in a shape you choose or
  drag it to, and keeps that shape for the next visit.
  - *Details:* The shapes are 16:9, 4:3, square or all the room, or the size its corner is
    dragged to, with a mouse, a finger or the arrow keys. A drag across the figure zooms into
    that part of it, or turns a figure in three dimensions; Plotly's tools move it and put it
    back. On a touch screen a drag on a card scrolls the page, except on a figure in three
    dimensions, which it turns.
- **A chart you zoomed offers the way back.** A drag with a mouse across a chart on its card
  zooms into it. Its heading then has an arrow that circles back, named "Reset zoom" to a
  pointer held over it and to a screen reader, which draws the chart as it was. A double press
  on the chart does the same.
- **A figure in three dimensions starts where it shows the most.** A surface is first seen
  from its low side, so that it rises away from you and hides none of itself. The cube of
  predictions is turned so that no corner lies on another.
  - *Details:* One of eight views, each 20 degrees off a diagonal of the scene, at one height:
    for a surface, the view the most of it faces; for points, the view that keeps the two
    closest of them furthest apart on the screen. No view looks down an axis or a diagonal.
    A surface starts with its axes as its flat plot has them, the first factor from left to
    right and the second from front to back, where that view shows at least 80% of what the
    best view shows. Its axes' words stay in view in a card of any width: a long title takes
    two lines, and a narrow card has smaller letters. It has no color bar, since its upright
    axis has the same numbers.
- **Step through the figures.** Use the window's arrows or the left and right keys.
- **Lines named where they end.** A chart of four lines or fewer names each line at its end, in
  its color, beside the legend, where its card is wide enough.
- **Save or copy a figure.** Take an image file, or an image on the clipboard to paste, for a
  report or a slide. Each chart says so on its card: a save icon under the chart at its right,
  apart from the expand icon beside its heading. Each is an icon alone, named "Save" and
  "Expand" to a pointer that rests on it and to a screen reader.
  - *Details:* A PNG or an SVG in the shape shown, under its title: on white in the light
    theme's colors, whatever the page shows, or on the dark theme's background when "Dark
    background" is ticked, for a dark slide.
- **The Python that draws it.** Each of the 17 charts shows code that runs as it is, and so
  do the other figures.
  - *Details:* The library's own call for the eleven charts the library draws, and Plotly's
    for the six the page draws itself. The other figures with code are the Pareto plot of the
    coefficients and their effects, how tightly to hold each factor or component, the overlay of the
    acceptable ranges (over a mixture's triangle too), the what-if curve, the FDS plot and the
    correlation maps. Where the library has the same chart as one the page draws, the tests
    compare the two.
- **One run, marked everywhere.** Rest on a run on a chart or in a table and it is ringed on
  every chart that draws the runs and shaded in the run sheet. A press or a tap keeps it;
  Escape lets it go.
- **Reading a chart.** Resting on a point names its run. A chart of several lines reads every
  line at one setting together. Each factor's effect is read with its interval.

#### Drawn to be read

- Axes and titles are in your words and units. A long title wraps. Units follow a name in
  square brackets, `Temperature [degC]`, on every axis, heading and title; a table you paste
  is read with its units in either kind of bracket.
- Every chart fits its card and is drawn again when its room changes.
- Light and dark themes. On a dark page a surface starts as dark as the page, with no glare.
- Colors that are even to the eye. Factorial aims for charts that are scientifically
  accurate and good to look at, so surfaces and maps are drawn in batlow, a Scientific
  color map (Crameri, 2018). A step in the color is a step in the value, with no band that
  the eye takes for an edge. It reads in gray, and without telling red from green. The
  pictures of the response surface on this page show it. Settings offers devon, la jolla and
  gray as well, and flips any of them.
- The numbers on a surface's lines have a halo, so they read on every band.
- Lines differ by pattern as well as color. A run's marker reads on every color of a surface.
- Each chart is one named picture to a screen reader, beside a table that holds its numbers.
- **A chart stays with you.** No chart offers to send itself to another company's servers.
  - *Details:* Plotly's.

### Take it with you

*A workbook, a notebook, a report, a file or a link.*

- **See the code behind every step.** Each step shows a Python script that runs as it is and
  gives the page's numbers, so that anyone can repeat your analysis without the app.
  [Show me](https://factori.al/?example=worked&show=py-analyse)
  - *Details:* A script of `process-improve` calls for the design, the comparison, the
    analysis, the best settings, the balance, the predictions and each figure. Tests run the
    code and compare.
- **A workbook for the lab.** The run sheet as a spreadsheet to fill in, which the app reads
  back. It is Run's one download.
  - *Details:* An .xlsx file. Two downloads of one study are the same file. It also keeps the
    targets and the specification limits typed in Learn, so they come back with the workbook.
- **Run sheet (.csv).** It opens in any spreadsheet or program.
  - *Details:* "or as .csv", beside the workbook.
- **Get a second opinion.** A link beside the run sheet's downloads opens
  [Second opinion](second-opinion/) in a new tab with the study's runs and the results they have.
  - *Details:* Fixed rules review the runs there, on your device: no language model, and
    nothing is sent. The page shows what it took each column to be before it reviews.
- **A notebook.** It holds the study's code, with a cell that draws each figure of the
  analysis.
  - *Details:* An .ipynb file: "Python notebook", the third button of Report, at Learn's foot.
- **A report to hand over.** One page that needs nothing else: the question, the design, the
  results, the analysis with its charts, the best settings, the next step and the code. View
  it in a tab of its own, or save it as a PDF.
  - *Details:* At Learn's foot, the word Report and three buttons side by side: View, Save as
    PDF and Python notebook. Save as PDF opens the report with the browser's print dialog over
    it, where "Save as PDF" writes the file: a page cannot write a PDF itself, and the
    browser's own print can, laid out by the report's print styles. Where the browser opens no
    tab, the report is downloaded as an .html file instead. A stamp gives the seed, a fingerprint of the study (its
    SHA-256) and a link that opens the same study. It ends with "Terms used": each word the
    report used that the page defines, with its meaning, since paper has no word to press.
    The software versions are at its foot. A chart's image takes a shape that suits it: a
    surface with equal axes as wide as its square plot and its color bar, a figure in three
    dimensions about as wide as it is tall, the others 720 pixels wide.
- **A link to a study.** It carries the study and its results. Whoever opens it has the same
  study, and Factorial's server never sees it. It is the quieter choice under Share, beside
  working on the study together, and it says what it is: not encrypted, and not to be taken back.
  - *Details:* The study is packed after the `#`, which a browser sends to no server. The link
    itself holds the study, so the email or chat that carries it can read it; a locker's link
    holds only a key, and removing the locker ends it.
- **Move your studies.** One study or all of them as a file, to take to another browser or
  another computer.
  - *Details:* The study file (.json) is plain JSON and carries a SHA-256 of each study. A
    study that builds on another names it there, so a file of both holds the campaign.
- **Old studies keep opening.** A link or a file saved by an earlier version opens in a
  later one.
  - *Details:* An earlier version refuses a newer study in a sentence, and opens no part of
    it. From study format 12 on, a version keeps a setting it does not know and takes no
    notice of it, so a later setting that only changes how a study looks opens in it.
- **Share.** It hands a study to the device's share sheet where the browser has one.
- **Work on a study together.** Share a study in a locker, and whoever opens the locker's link has
  the same study: results typed in any of your browsers reach the others. The server keeps the
  study encrypted, and cannot read it. Before a locker is made, the app says who will see the
  study and how to stop.
  - *Details:* "Share this study", in Run, asks first, in a few lines that say who sees the
    study, what the server keeps and how to stop; How Factorial works answers the rest, under
    "Can I work on a study with others?". It names the method, end-to-end encryption as in Signal and
    WhatsApp, and the one difference: there no key is sent, and here the key travels in the link. A picture shows the study going through the server
    encrypted and the key going around it, in the link; under it, the page encrypts a line in front
    of the reader with the app's own code, shows the bytes the server would keep, and opens the
    line again, with links to that code and to the server's. The locker's link carries a secret after the `#`,
    which a browser sends to no server. From it the browser derives the key that encrypts the study
    (AES-GCM, 256 bits), a token that lets a browser change the locker, and the locker's name, the
    SHA-256 of the token. The server holds the name and the encrypted study, padded to 4, 16 or
    64 KiB so that its size does not say how many runs it has. A page that uses a locker looks at it when
    it opens, when you come back to it, every 15 seconds while it is in view, and a moment after a
    result or the procedure changes. A result changed in two browsers keeps the one that reached
    the locker first, and the page says which it replaced. The locker keeps the runs it was shared with: a study whose
    runs change afterwards stops keeping in step, and can be shared in a new locker. A locker nobody
    changes for 30 days is removed, and "Remove the locker for everyone" removes it at once; each
    browser keeps its own copy of the study. The study file leaves a locker out.
- **Examples by name.** The book's 24 examples and 3 published examples each open from a
  link.
  - *Details:* With `?book=<name>` and with `?example=<name>`.

## Next

### Plan the next round

*What the results call for, and the rounds of a campaign.*

- **What to do next.** What the results call for, with one button: more runs for this design,
  confirmation runs, or a new study with its ranges moved towards better results.
  [Show me](https://factori.al/?example=worked&show=next)
  - *Details:* Runs added to the design are a fold-over, axial runs, center runs, runs chosen
    for the model, runs where a model of every run expects the most to gain (when no quadratic
    fits the results), or every run again. The study is then analyzed with the largest model its
    runs fit, or with main effects and squares when it aims at those and its runs cannot fit the
    full quadratic model. The new study's ranges move along the steepest ascent. A factor whose
    effect the runs do not tell from the noise moves with them, and the page says that its range
    may as well stay; the noise is judged as the findings judge it, by Lenth's margin in a design
    with no run to spare. Center runs join the runs before in no block of their own, and the page
    says that a shift of the process between the two days would look the same as curvature.
- **The path past your ranges, as runs to make.** When better results lie past the ranges, the
  app lists four runs along the path of steepest ascent, each with its settings. You make
  them one at a time and stop at the first that does worse than the run before it. One
  press then starts a new study centered on the best run.
  - *Details:* The runs join the end of the run sheet in the path's order and never enter
    the fit. Each shows what the model predicts there, as a guide only. The app says which
    run is best so far and which to make next. One press takes them off again. The path
    stops before its first run past a limit on the settings or a factor's possible range.
- **Runs from a model of every run.** When the results do not follow a smooth curve, a Gaussian
  process of every run can say where to look next: where it expects the most to gain over the
  best so far. Each run says why: it looks better, or little is known there.
  - *Details:* For a goal of the largest or smallest result, or of a target once it is
    typed, numeric factors, and at least three more results than factors. For a target, the
    best so far is the one nearest it. One press fits the model and lists 1, 2, 4 or 8 runs
    to make before any result is read; another adds them to the run sheet as runs of the
    study. The limits on the settings are kept. In a study run in blocks, the shifts between
    the blocks are taken out of the results first, in one fit with the largest model that
    the runs tell apart from them, so a day that read high is not taken for a better region;
    the best so far and the predictions are then those of the average block, and the page
    says so. Where the design or the results so far cannot tell an interaction from a shift,
    the page names the two factors, takes it that they do not act together, and says what
    settles it: the results still to come, every run made again, or center runs in the next
    study. How well the runs tell them apart decides, on the settings planned and on those
    typed as they were measured: a term with less than 1% of its own beside the others is
    left out. A factor gets a curve where some runs are set in the middle of its range,
    half-way to an end or nearer the middle, and some farther out, and where its runs in the
    middle are not just those of the factors before it. Where a shift is known only roughly,
    the page says so with its interval: a central composite design of 3 or 4 factors in 2
    blocks with 1 center run says it on its plan. Where the curves leave no room for the
    interactions beside the shifts, the page says that it fits the curves. Where a curve is
    one with the shift, as in a cube and its axial runs before their center runs have
    results, it suggests no run, and says what settles that. When the model expects to
    gain less than 1% of the range of the results (for a target, of the best's distance from
    it), it says to confirm the best settings instead. A window typed in Learn for
    another response steers the runs toward it: each response held has a model of its own,
    the gain at a run is weighted by the chance that every model's mean is inside its window
    there, and each run shows that chance. While by the models no run so far is inside the
    windows, the first run goes where they are likeliest to be met. A window of one value,
    or a response whose results are all the same, is refused, and new results or windows
    take the runs shown away. The model can put two runs closer together than a plant sets
    them apart: a run that, rounded, is a run above it is left out, and the page says how
    many of the runs asked for were left out that way.
- **Every move has its price.** Each way to go on says how many runs it adds and what the
  study then holds: "8 more runs: 19 in this study". A campaign says how many runs it holds
  so far.
  - *Details:* There is no budget to set against a price: what a campaign may spend is often
    decided a round at a time. A new study's runs are counted on their own. A round that is
    not in this browser is not counted, and the app says so.
- **See a move's runs before you make them.** Under its price, each way of adding runs
  lists the runs it would add, each with its settings and what that run is for.
  - *Details:* With two or three numeric factors the runs are also drawn on a square or a
    cube: a ring for each setting already run, a filled point for each run to add. Nothing
    is added by looking.
- **A campaign of rounds.** A study started from another is the next round of its campaign.
  Next lists the rounds: each one's runs, its best result so far, and a button that opens it.
  - *Details:* The link between two rounds goes with the study through its file, its link and
    its workbook. A study's own file holds the rounds before it; a link holds the one study
    and names the round before. The app says when a run or a result of an earlier round
    changed after a later round was built on it. A study that stands alone lists no rounds.
- **The campaign on one map and one chart.** Every run of every round where it was made,
  over two factors, with each round's model drawn inside that round's own ranges. Beside it,
  every run in the order they were made, with the best result so far.
  - *Details:* A box marks each round's ranges, and one scale of color serves every round.
    The two factors are those of the map beside the run sheet. A choice shows the campaign as it
    stood after an earlier round. A target is a level line. With a round whose order made is not
    known, an imported one, the runs are listed round by round, with no best so far. Each chart opens large and shows
    Python that draws it.

## Around the study

### Easy to use

*On a phone or at a desk, in light or dark, with nothing held back.*

- **Four stages, one page.** One bar at the top holds Design, Run, Learn and Next, each marked
  with how far it has got. It stays in view as the page scrolls.
- **A stage named in a sentence leads to it.** Where the page says "enter them in Run" or "once
  Learn has analyzed them", the stage's name is a link, with the dot of that stage, in its
  color, before it. So is a stage named in the line under the bar, in what Learn says, and in
  the Feedback dialog, which closes to show it.
- **The study's name heads the page.** It is under the bar, with the page's width, so a long
  name is read whole on a phone and on a desk.
- **A new study in one press.** The bar has a button for it, in words, on every stage.
  - *Details:* The bar is one row on a desk, about 50 px tall, and two on a phone. A line
    under it says what the app is doing. That line is no part of the bar, so neither the bar
    nor the page moves when it comes and goes. An error stays, in room of its own, and the
    bar is taller while it shows. So does the line while Python starts have room of its own,
    with something to read under it (below). What is kept under the bar follows its height:
    the map beside the run sheet, a section the page scrolls to, and a floating map, which
    goes back to where you put it when the bar is its usual height again.
- **The button you pressed says it is at work.** While the app works on what a press asked
  for, a dot pulses at the button's right edge, so a press never looks ignored.
  - *Details:* The dot comes after 0.3 seconds, so an answer that is there at once flashes
    nothing, and it stays until every question of that press is answered. The button keeps
    the keyboard.
- **The question in one line.** On Run and Learn the response, the factors and the aim are one
  line, so the runs and the results have the page's width. "Change" opens the same form that
  Design has.
  - *Details:* The line names up to six factors with their ranges and counts the rest. A
    change made there is the study's, and a changed plan is flagged as before. The line is
    closed on the way in from Design, and stays as you leave it between Run and Learn.
- **A first visit is welcomed.** The first screen says what Factorial is for, in plain words,
  and shows a study's four steps: Design, Run, Learn and Next. "Start my first experiment"
  leads to a blank question. The other two ways in are a finished study to look at, and data
  you have.
  - *Details:* The welcome goes once you start, open a study or leave Design. A question
    begun there is kept as a draft. A reader with a study kept in the browser is picked up
    where they left off, with no welcome: the study opens on the stage it was left on. A
    study from a link or a file opens on the stage its results call for.
- **The welcome says what stands behind an answer.** Under its promises are four facts: the
  printed numbers Factorial reproduces, its designs, the experiments and designs of its
  catalog, and that no language model designs or analyzes your data. Each leads to the page
  that shows it.
  - *Details:* A large count is cut to a round number and said as "over". Under the four are
    the day of the last check against other software, and the number of automated tests a
    version passes before it is published. The four are side by side on a desk, and one under
    another on a phone.
- **Something to read while Python starts.** Under the line that says how far the start has
  got, one thing Factorial can do, on a plum tint of its own, headed "Did you know that in
  Factorial you can:". Each is 13 words at most, read in a few seconds, and it stays as the
  line over it changes, to the end of the first analysis. Each visit shows the next of 25:
  most say what you can design or learn, and the rest say how the app works.
  - *Details:* The line and the fact are part of the page, over nothing. The fact stays under
    each line after the start: Python ready, the packages for fitting models, and the analysis
    a reopened study begins, to "Analysis complete.". It goes with the last line, about six
    seconds after it: at the top of the page, the page then moves up by the fact's height; a
    reader scrolled down keeps their place. A line that stays, such as an error, takes the
    fact's place at once. While the fact shows, the bar scrolls with the page, since the two
    together are tall on a phone. On a phone the line has room for two rows, so a line of
    two rows moves nothing under it. A stage that a fact names is a link, as in any sentence. A
    screen reader says the line each time it changes, and does not say the fact again with it.
    The browser keeps which fact is next, and no more.
- **Use it from an AI assistant.** The tools this app runs also answer an assistant
  that speaks MCP, such as Claude or Copilot, on your own computer or your company's: the
  assistant holds the conversation, and the package makes the design and every number. The
  welcome and the footer link to the package's page on how to connect one.
- **A study planned with an assistant opens from a link.** The assistant ends with a link
  that opens the study in Design, with its factors, responses, limits and aim in the form. You
  check each line and make the run sheet: the app makes the design, never the assistant.
  - *Details:* The package's tool `open_in_factorial` writes the link. It carries the brief
    only, packed after the address's "#", which a browser sends to no server. The page says
    "Opened from a link", with how many factors, responses and limits the study has, and that
    nothing is made yet. The brief is kept in this browser as one typed here is, and the link
    leaves the address, so a reload shows the brief with your changes. A brief the page
    cannot read is refused whole, and the page says why: you are never shown a study with a
    factor or a limit left out. A mixture study is not carried yet.
- **A color for each step.** Design is blue, Run is ochre, Learn is green and Next is red:
  in the bar, in the welcome, and in the app's mark and its browser icon. Every screen says
  which step it is: what you choose there and the button to press there are in the step's
  color.
  - *Details:* A button that leads to the next step wears that step's color: "Make the run
    sheet" is ochre, "See what the results say" is green. In the bar the steps are points on
    one line; the step you are in has the larger point and its name in bold, so nothing rests
    on color alone.
- **Drawn with an experiment's own marks.** A choice is a point, as a run is on a design: a
  ring until you choose it, then filled. The four aims are levels on one axis. Nothing has a
  box with a colored edge, and nothing is rounded but a point.
  - *Details:* A chosen point is also drawn when the system forces its own colors. A note
    that asks for a look is marked with an ochre diamond.
- **Red only when something failed.** A setting the page waits for you to change, such as a
  design type that does not take your factors, is said in ochre beside an ochre diamond, and
  the sentence says what to do next. Red is kept for what went wrong: an analysis that
  could not run, a report that did not go.
  - *Details:* A box whose value the page waits for has an ochre edge. A box that cannot be
    ticked now, such as sending your study before there is a run sheet, is gray, and the line
    under it says why.
- **Checks you can read at a glance.** Under Learn's answer a check is a point: round and
  green when it passed, an ochre diamond when there is something to look at, a ring when the
  page cannot tell.
  - *Details:* The shape says it, so the color is not the only sign. A screen reader hears
    "Passed", "To look at" or "Cannot tell".
- **Headings of its own, text in your device's font.** The headings, Learn's answer and the
  question read back are set in Outfit, served from the app's own files. Body text, tables
  and numbers are in your device's own font, where they read plainest.
  - *Details:* Until Outfit has loaded, the device's own font stands in for it.
- **Your numbers in ink.** What you typed or measured is in blue ink. What Factorial worked
  out is in print.
  - *Details:* A simulated result is gray and in italics, as pencil, until you type over it.
- **Every page has the same top line and footer.** The pages on how Factorial works, the user
  guide, how it is checked, the design catalog, the textbooks' answers and the page for
  learning each have the color-mode switch at the top and end in the same links, in the same
  order.
  - *Details:* A mode chosen on one page is the mode of the next. The footer marks the page
    you are on. It names each page in one to three words, and no name takes a second line on
    a phone.
- **One menu holds every way in.** "Studies", in the bar beside "New study", opens it: a new study, the
  welcome page, your studies, the worked example, data you have, and the design catalog. It also
  shares the study and shows its report.
  - *Details:* The menu is a list of buttons under a button. Tab walks it, and a choice,
    Escape, or a press elsewhere closes it. On a wide screen the bar also links to the design
    catalog. On a phone the list spans the screen under the bar. "Welcome page" opens the page a
    first visit sees, a blank question under the welcome, which a reader with a study kept in this
    browser does not otherwise see. The study that was on the page stays in Your studies.
- **Nothing is held back.** Every design, chart and option is on the page for every reader.
  No setting takes a part of the page away.
- **Words explained where you meet them.** A term on the page has a dotted underline and
  opens its definition, in the book's words.
  - *Details:* The glossary holds 86 terms. A definition opens on a hover, a press or the
    keyboard. A touch screen is told once that a press and hold opens it: when the reader
    first scrolls, so the tip lies over no part of the first screen.
- **A definition leads to its idea.** Under most definitions, "See it in context" opens the
  concept map at that idea, with the ideas around it and the way into the book.
  - *Details:* 68 of the 86 terms have the link, and so do a design's name in the list of
    designs, the words over that list, Spare runs and Power, and each measure of "Compare them
    in detail" the map has a term for, all but the runs and whether a design fits the model. It opens in a tab of its own,
    so the study stays as it is. A finger, a mouse and the keyboard each reach it. Without a
    network it is left out, unless the copy kept for use offline holds the map.
- **A phone, a tablet or a desk.** The layout, the tables and the charts fit each.
- **Settings that travel with the study.** "Settings", under "Studies", chooses the colors
  the charts are drawn in (batlow, devon, la jolla or gray), the decimal mark, a period
  or a comma, and the significance level: 0.01, 0.05 or 0.10. The study keeps the choices,
  so its link and its file show others what you see.
  - *Details:* Each map's colors are drawn from "Low" to "High", as the charts draw them,
    and a switch flips the chosen map. A study's own settings always win. A tick keeps them
    for your new studies too, in this browser. With a comma, the page writes 1,5 in its
    sentences, tables, equations and charts, and reads 1,5 where you type a range; a new
    reader starts with the period, whatever the browser's language. The Python code, the
    limits as you typed them, and the notes and reasons Python writes keep the period. Dates are written day first, 25 November 2026,
    whatever the browser's language. A study with settings is saved in study format 12. A workbook
    carries them too. The Python shown names the study's color map where the code draws one
    itself, and redraws in it the surface of a figure the library draws in batlow.
    The significance level is 0.05 unless you change it, and the confidence of
    every interval is one minus it: 99%, 95% or 90%. Every test, every interval, Lenth's
    margins and a design's power follow it, the page's words name it ("99% interval"), and
    the Python code shown passes it to the library. It changes what a study finds, so a study
    judged at 0.01 or 0.10 is saved in study format 13: a page from before the setting
    refuses the study, and never judges it at 0.05.
- **Light, dark or the system's colors.** The choice is kept in the browser.
- **The keyboard and a screen reader.** Every control can be reached and has a name.
  - *Details:* A link past the header, sortable headings, labeled controls, and text that
    meets WCAG AA contrast in both themes.
- **Tables that sort.** The table of the effects also downloads for a spreadsheet.
  - *Details:* The coefficients table downloads as .csv. A press on a heading sorts by it, and a
    second press turns the order. The column sorted by has an arrow that says which way. The other
    headings show an arrow under the pointer or the keyboard, and on a touch screen, which has no
    pointer to rest, each keeps its arrow.
- **The page does not freeze.** It scrolls and takes typing while it computes, and a long
  search can be stopped.
  - *Details:* Python runs in a worker.
- **Errors in one sentence.** Each says what to change. A name the analysis would refuse is
  refused as it is typed, with a name that works.
- **Your work is kept.** Every study is saved in the browser as you work, with a draft of a
  question not yet finished. Your studies, in the study's menu, lists them, to open, share
  or delete.
  [Show me](https://factori.al/?example=worked&show=library)
- **Feedback.** Send it from the bar or the footer, or beside an analysis that failed. A list
  shows what is sent. Learn also asks for it, under the answer of a study of your own.
  - *Details:* A link can open the form with a request written, as "Request it" does beside
    each design the app does not make yet. Nothing is sent until you press Send. The screenshot
    is shown small; "Look at it closely" shows it at the form's width, to read what it holds
    before it goes. The ask in Learn is made until you answer it, with "Tell me what you think"
    or "No thanks", and then not again in that browser; the worked example does not ask.
- **A footer to scan.** What Factorial is in a sentence, a button to this list, links in named
  groups, what is kept on the device, and which version of the app you have. The links are
  Open the app, User guide, Design catalog, Second opinion, Is it accurate? and Learn experimental design,
  then How it works, Python package and AI assistants.
  - *Details:* The version is the commit the app was built from, as a link to it, and the day and
    time of that commit, in your own time zone on a 24-hour clock. A report sent from Feedback ends with the same version.

### Learn the method

*A worked example, a free textbook, and every word defined.*

- **Links into the book.** Each design and each measure links to its place in *Process
  Improvement using Data* (<https://learnche.org/pid>). A defined word leads there by way of
  its idea in the concept map. The book opens in one tab beside the app, and a later link goes
  to that tab.
  - *Details:* A term of the concept map links to the page of the book it quotes, at the term's
    own label there or, without one, its section's, in the book's tab.
- **The worked example.** It opens at once, and can be run again in the tab. Its banner says
  what the example is about and has a button, "Start my own study", for a reader sent a link
  to it.
  - *Details:* A reactor's yield, studied over Temperature, Pressure and Flow in the 15 runs
    of a Box-Behnken design. The welcome's button to it reads "See a worked example". On a
    phone its banner is one line, so the answer under it is on the first screen.
- **A walkthrough of the worked example.** For a reader new to designed experiments: "Walk me
  through it", on the example's banner, goes through the four stages from Design to Next. A
  note over each stage says why the stage is there and what to look at.
  - *Details:* The example still opens on its answer; the walkthrough is asked for. A note's
    heading is its stage as the bar shows it: the same point, color and letters. Each note
    has Back, the way to the next stage and "End the walkthrough", and the last leads to a
    study of your own. The note follows a stage chosen by its tab. On a phone the button reads
    "Guide me", and stands in place of "Run again". The walkthrough ends when another study
    takes the page, and is not kept over a reload.
- **"Why this step?" on a study of your own.** One line over each stage opens a note that
  says why the stage is there and what to do in it.
  - *Details:* What the walkthrough says of the worked example, said of any study. The note
    is closed until you ask for it, is headed by its stage as the bar shows it, and follows
    the stage on show, open or closed as you left it. The worked example offers its
    walkthrough in its place, and a first visit its welcome.
- **Practice on a known process.** It shows the true model beside the fitted one.
- **The user guide.** This list, as a page of the app. A point that ends with Show me
  opens the app on an example of it, at the part of the page that has it. Each of the 17
  charts has its picture. A box finds a word, and a button in each part opens the details of
  its points.
  - *Details:* It is drawn from the document the app is described from, which a test holds to
    the app.
- **[How Factorial works](technical-details-how-factorial-works.html).** What runs where, what is sent and what is not, and how
  to run a copy of your own.
  - *Details:* The About page: what runs where, what reaches a server, the versions loaded,
    and how to build and serve the app yourself.
- **Answers for the person who approves software.** How Factorial works opens with the nine
  questions an organization asks first, each with a short answer: where the data goes, what
  the server keeps, which hosts a page contacts, what it costs and how the numbers are
  checked.
  - *Details:* Two buttons copy the answers as text, for an approval form or an email, and
    a link to them. Under the answers: the four names a firewall has to allow, the security
    headers the server sends, the license and the file that pins each version. In short,
    the page also says that Factorial is free for everyone you work with, and why.
- **Learn experimental design.** The book's chapter, the course, the course's videos and the
  concept map are on one page. It is under [More at factori.al](#more-at-factorial).
- **The package's documentation.** It is at <https://kgdunn.github.io/process-improve/>.

### Your data and your trust

*Your data stays on your device, and the answers are checked.*

What a careful reader, or an organization, asks before using a tool.

#### Where your data goes

- **Nowhere you do not send it.** What you type, your results and your analyses stay in your
  browser. There is no account to make, and nothing follows you around the web.
  - *Details:* Python (CPython in WebAssembly) runs in the tab. The server sends the app's
    files, keeps the encrypted study of each locker, and nothing more: it has no database, no
    accounts, no cookies and no tracking script. A Content-Security-Policy names every host a
    page may load from or send to: the site, jsDelivr and PyPI. Plotly.js, which draws the
    charts, runs only if its bytes are those the build checked (its SHA-384).
- **We count visits, not people.** We see how often a page is opened. We do not see who
  opened it, or anything they did there.
  - *Details:* One access-log line per request, with the address cut to its network before
    it is written, kept for 366 days to count visits. A usage report for the operator gives
    the visits to each page by day, week or month, from the access log, with nothing of a
    reader's in it, and how long Python took to start: as it starts, the app asks the site
    for one small file twice, which names the step the start has reached and nothing of the
    reader's. A link someone posted may name the place it was posted
    (`?ref=newsletter`), so that its visits are counted apart: a word for the place, never
    for a person. The app drops it from the address once open.
- **How many people used it, in the footer.** Under "Behind it", a line of the last 90 days
  with a red dot on the last 24 hours, and their count: "30 users, last 24 hours".
  - *Details:* A user is a network and a browser in a day, so the count is approximate. The
    server writes the numbers, and nothing else, to a public file each hour, and the footer of
    every page draws it. A copy of Factorial at another address has no such file and leaves
    the line out.
- **Two things are sent, and only when you ask.** Feedback goes when you press Send, and holds only
  what the form lists. A study you share in a locker goes encrypted, with a key that only the locker's
  link holds.
  - *Details:* The feedback relay emails a report and keeps nothing. The encrypted study locker keeps one
    encrypted copy of each locker's study, and hands it to whoever names the locker; its log names no
    locker. A network may make 20 lockers a day.

#### With no network, or on your own server

- **Use it with no network.** After a first visit the app is saved on your device. The footer
  says in plain words whether Factorial works without internet here and how much room it
  takes, and each button says what it does.
  - *Details:* A copy of the app, Python and its packages is saved in the browser: from about
    170 MB to about 240 MB as most browsers count it, and about 510 MB as one does. The charts
    and Excel files are saved with it, about 12 MB of that, so the whole app works offline
    with nothing to press. A browser set to save data is not sent them unasked: there, a
    button adds them. The footer says where working offline helps: when traveling, or in a
    factory or laboratory without internet. One button, "Free up space", removes Factorial's
    tools from the device, and a line under it says what follows: your saved studies stay,
    Factorial then needs internet to open, and the tools can be saved again later. The copy
    holds this list and How Factorial works too. A
    larger page, such as the design catalog, is kept once it has been opened with a network;
    until then it says that it needs one, with the way back to the app.
- **Your organization can run its own copy.** The app is a folder of plain files that any web
  server can serve, an internal one included.
  - *Details:* It is built with one command. The Python release and each package are pinned,
    and the About page shows the versions a copy loads.
- **Open source.** Anyone can read the code, and it is free to use.
  - *Details:* Under the MIT license.

#### Files and links from other people

- **A file or a link cannot run anything.** The app reads the numbers and the words in a
  workbook, a table or a link, and nothing else in it.
  - *Details:* A workbook's formulas are never evaluated, and a model is never read from a
    file as text. A link is checked field by field before any of it is used. A table of your
    own is held to 2 MB, 60 columns and 2,000 runs.
- **What you download is safe to open.** A file the app writes holds numbers and text, and
  no formula for a spreadsheet to run.
  - *Details:* Text a spreadsheet would run as a formula is written to .csv so that it stays
    text.
- **A private connection.** What passes between your browser and the site cannot be read or
  changed on the way, and no other site can show Factorial inside a page of its own.
  - *Details:* The site is served over HTTPS with strict transport security, and refuses to
    be framed.

#### Why the answers can be trusted

- **Checked against the books.** For the book's 24 examples the app gives the numbers the
  book prints, and a page reports how closely the numbers of 27 sources are reproduced.
  - *Details:* The app's results for the book's examples are held to the printed numbers by
    tests. The reproduction page reports how closely the library gives the numbers its
    sources print.
- **Checked against other software.** The designs Factorial builds are compared with the
  designs that eight open-source packages in R and Python build, and a page says where they
  differ.
  - *Details:* Each package builds the design a source prints, and the check that measures
    Factorial's design measures the package's too. The packages are FrF2, DoE.base, rsm and
    daewr in R, and pydoe, dexpy, OApackage and definitive-screening-design in
    Python.
- **Tested before you see it.** Every change is checked by about 6,000 automated tests of
  the app (Dec 2026), and only a version that passes is published.
  - *Details:* The count is of the app's own tests, in Python and in JavaScript, and leaves out
    those of the library. The tests cover the page's logic, every call into Python, the page in a real
    browser, and the app under real WebAssembly. A build is sent to factori.al after it
    passes its smoke tests, and is tested there again, and every week.
- **A faulty version can be taken back at once.**
  - *Details:* Deploys can be undone with one action, to the build before or to a named
    commit.
- **The code is checked for security faults.** This is done on every change and every week.
  - *Details:* The code is scanned with CodeQL on every pull request and every week.

### More at factori.al

*The design catalog, the concept map, and more.*

- **[The design catalog](catalog/).** More than 1,400 experiments and designs
  (Dec 2026) to search, compare and open in Factorial with one click.
  - *Details:* Published experiments and designs from 27 sources, 1956 to 2026, and designs
    the library makes. The page opens on the search and on searches to try. Under them is a
    table of the designs by size: a row for each number of factors, a column for each band of
    the number of experiments. A cell's color is the most that a design of that size can tell
    you: each factor's own effect, how factors act together, or curvature, in three colors of
    the charts' own color map. A row's number is a button that opens the row into its families
    of design, each mark colored the same way, and a press on a cell or a mark lists its
    designs. Search in words, or filter by family, field, runs, factors and model. Where a
    design is from, a book or paper or Factorial itself, is a filter that says what the two
    kinds are. The lists by book and by field, and "Is it accurate?", are links at the foot of the page. The list has
    one line for each design: its family and size, a mark for what it estimates in its cell's
    color, a small picture of its runs with a key over the list, and a button that opens it in
    Factorial. Entries that are the same runs are one line: a button under its name says in how
    many places the design is printed, and opens onto them, each with its source and its own way
    to open. The count over the list says how many designs it holds, and how many of them are
    different. A list of one family has the family's card over it: what a design of the family
    is, when it is used, what to watch for, the families it can lead to, the work that first
    published it, and a link to it on the concept map. A family's name in an open row of the
    table is a button that lists the family's designs of the row under that card. The filter
    for the years has a strip of bars over its two boxes: a
    bar's height is the number of designs published in its five years, and a drag across the
    strip, or a press on a bar, fills the boxes. A design's page links to where its source
    prints it, projects its runs onto two or three factors, and draws its correlation map. A
    design the library makes itself has a "Checked" note: the sources that print a design of
    its kind and size, the other packages that build it as the library does, and a link to
    the page on validation. Its card counts them. A design no source prints names the
    packages alone. Up
    to four designs are compared side by side. More than 1,100 designs open in Factorial with
    one click. There is a page for each of 30 fields and for each source, a list of errata, a
    feed, and forms to propose a published design or share a case study.
- **[Is it accurate?](validation.html).** What Factorial is checked against, on one page: the
  books and papers that print its designs, and the other software that builds them.
  - *Details:* The footer's link has the page's name, "Is it accurate?", on every page. The
    page counts the sources and the packages, and the printed numbers that were worked out
    again, that agree, and that differ. It counts those that differ by their reason: an error
    in the source, rounding in the source, another method, a quiz option that is wrong on
    purpose, a limit of Factorial, and a reason not known yet. It then counts the differences
    reported to other packages, and the gaps found in Factorial. A grid has a row for each
    kind of design, with the packages it was compared with: a point where a package gives the
    same design, and a ring where it differs in places for a known reason. It links to the textbooks' answers and to the full record in
    the library's documentation, and gives the day of the last check against the other
    software.
- **[Reproduced from the books](catalog/reproduced/).** How many of the numbers its sources
  print the library gives too, and the reason for each one that differs.
  - *Details:* The page is headed "Factorial matches the major textbooks", over how many
    printed numbers match and a sentence that the rest are explained below, which counts
    those whose reason is not known yet. One bar holds every printed number that was worked
    again. The others are a cascade of reasons: the book rounds sooner, a misprint or slip in the book, another
    method, a multiple-choice option that is wrong on purpose, a reason not known yet, and a
    method Factorial does not have yet. Each reason shows one number as an example, and "See
    another" shows the next; a number is named in plain words, such as "a sum of squares" or
    "an F ratio". A row for each source opens onto its own counts and its own page. "Search
    every case" lists the cases under the bar's names: matches the book, differs and we know
    why, multiple choice wrong on purpose, and differs with the reason not known yet. A case is
    listed under the last of these that one of its numbers is under, so it matches only when
    every number does. Each number of a case that differs is listed with why. A source's own
    page uses the same names and colors: a bar of every number it prints, each of its
    examples under its name, the misprints found in it, and what Factorial cannot compute yet.
    "Search the book's cases" there opens that source's cases here. The page opens from "Is
    it accurate?", and its way back leads there.
- **[Learn experimental design](map/).** Three ways to learn, on one page with the concept
  map: read the chapter of *Process Improvement using Data*, take the Coursera course
  Experimentation for Improvement, or watch the course's videos on YouTube.
  - *Details:* The course is free to preview on Coursera; its certificate is paid. The videos
    are the course's own, without its quizzes and course material. The
    book's DOI is under the chapter, as text: one press selects it, to copy. A press anywhere
    on a card follows its link. On a phone the three are one under the other, with the map's
    heading on the first screen.
- **The concept map.** It is on the page for learning, under the three ways to learn.
  236 ideas of designed experiments and 488 links between them, in 14 topics, each with its definition, the book's line and a link into the book. It has
  three depths to choose from, side by side: Beginner, Intermediate and Adventurous.
  Zoom and fit are buttons on the map's corner (under the map on a phone), and the keyboard
  works too: + and - zoom, f fits all the topics, e shows the link labels, the arrow keys
  move the map while the pointer or the focus is on it, and ? lists the keys.
  - *Details:* "How this map was made" is closed until the reader opens it. An address
    that names an idea opens at the map, on that idea. "Compare
    books" sets two other textbooks beside this one: the links go, and a ring on each topic
    and each term says which of the three books has it. The names of a selected idea's
    neighbors take whichever place by their idea is clear, and a topic's name too wide for
    its ring is beside the topic.
- **[The multivariate page](mva/).** For data with many measurements of each row: PCA and
  PLS on an example or your own file.
  - *Details:* A data table with each variable's distribution in its heading, linked score,
    loading, SPE and T² plots, SPE and T² limits of their own for the rows you exclude, "How
    many components?" by cross-validation, which says so when it supports none, and "Why are these
    rows different?". Rows you exclude and sets you save stay with their rows through a filter,
    an undo and the project file; where another reading of the file gives other row ids they are
    dropped, and the page says so. The app does not link to it yet ([#1227](https://github.com/kgdunn/process-improve/issues/1227)).
- **[Second opinion](second-opinion/).** A second opinion on a designed experiment: its
  design, its power, the numbers it prints and its conclusions. Send in a report of your
  own, open one of three stored examples, or run the reviewer skill on your own computer. A
  report is read by the reviewer, a skill of process-improve that a language model runs, and
  the page says so. A table of runs is reviewed by fixed rules on your device, with no
  language model, no email address and no cost: for now its form is on the page only when
  "Get a second opinion", beside a study's run sheet in Factorial, opens the page. Its
  address was `/review/` until 11 December 2026, and a link to that address still opens it.
  - *Details:* The page opens on one form, "Your report", and asks for nothing else. The form
    for a table of runs, "Your runs", is off the page for now: it is on show only when
    Factorial opens the page for a study's runs. There a line over the two forms says to use
    one of them: you do not need both. Each form begins with which of the two it is: "Either:
    stays on your device" over "Your runs", and "Or: sent to a language model" over "Your
    report". In "Your runs", paste the table of an experiment's runs from a
    spreadsheet, or choose a .csv or .xlsx file. The page reads it as the app reads a table
    into a study, and guesses what each column is: a factor, a result, the block, the run
    order, or not used. You correct the guesses, and say whether the rows are in the order the
    runs were made. A column named as the run order (or Design-Expert's Run) says it for each run,
    and the runs are
    taken in that order, a block at a time when the order starts again in each block: a table
    sorted by its factors is then checked for a drift too.
    Fixed rules then ask the tools the same questions of every table: balance, aliasing,
    degrees of freedom, power, whether the order of the runs follows a factor, curvature, lack
    of fit, the residuals, and a run far out of line, which is fitted again without that run.
    The lines that the order of the runs, the residuals and a run out of line are judged by depend on
    the size of the design: each is the chance that a sound table of these runs and this model looks as
    bad. The order made is compared with 4000 random orders of the same runs, and so is a plan listed one
    part after another, such as a Box-Behnken design or a factorial made twice. The largest residual is
    judged by its t distribution, for all the runs of all the responses at once. Where the model cannot say
    which run is the wrong one, the review says so and names the three likeliest at most; the fit is made
    again without a run only when that run is likelier than all the others together. Where the runs are too
    few to tell, as when the model leaves fewer than 5 degrees of freedom, the review says so and does not
    say that all is well. A two-level design with as many terms as runs has its effects judged against one
    another by Lenth's method, when they are more than three.
    The model fitted is the richest one whose terms the runs with a result can estimate, beside their
    blocks: a term confounded with the blocks, and a setting that moves with another in every run,
    are named and left out. The centre runs of a
    two-level design are its check for curvature, one centre run included, and one that shows a
    curve is not called a run out of line. With settings typed as they were measured, or with three
    settings of some factors, curvature is tested by one term, the sum of the squared settings; where
    the runs cannot tell it from other effects, the review says that no test was made. Factors that add up to one total in every run, as
    fractions, percentages or amounts, are read as the parts of a mixture, beside any process
    factors: a blending model is fitted, and their correlation is not called a fault. A factor of three
    labels or more is fitted by its coefficients. A fit that the tools refuse is said to be
    refused, with the reason, and is not taken for a table with no results.
    The spread of the residuals is judged against pure noise on the same runs, so runs made in
    duplicate do not raise a doubt by themselves. Where the runs cannot show whether the spread is
    even, as with every setting made twice and a term for each, the review does not call it even.
    Each calculation is a row of the table that says why it is made. A report on the same runs
    is optional: each effect, coefficient, standard error, t ratio and p-value of a table that the
    rules can read is compared with what the tools compute. A number in a sentence counts only where it
    agrees with the fit. A
    table that lists some terms of the model is compared with a fit of those terms, as a report
    of a reduced model prints. The review counts three kinds apart. Numbers that are the fit's.
    Numbers that are the fit's by one reading of their whole column. The column's own heading
    can state it ("Effect", "p-value (one-sided)", "Coefficient (natural units)"), and the column
    is judged by it. A reading that no heading states counts only when it gives every number of
    the column: the review then says how the numbers stand to the fit's ("each is twice the
    fit's"), and that it cannot tell. And numbers that are wrong: out of line with their column,
    or with their row (a coefficient over its standard error is its t ratio, and the p-value
    follows from that). In a column that holds effects in some rows and coefficients in others,
    the rows that are not the fit's are named, and no other row is called wrong. A heading that
    names what the rules do not compute, such as robust errors, keeps its column from being
    judged; so does a caption or footnote of the table that says it of the statistic by name
    ("p-values adjusted by ..."), which the review quotes. No other words of the report change
    a mark, and none confirm a number. A column or a table that was not read is named, and so is
    how many runs the check for runs out of line could not judge. The review says that fixed rules wrote it, leaves the checks
    that need a reader marked as not checked, and is checked and drawn as any other, with the
    Python code and the button that opens the runs in Factorial. The table is sent nowhere. As a
    review ends, the page asks the site for one small file, so that the site can count the
    review: the request holds nothing of the table.
    "Get a second opinion", beside a study's run sheet in Factorial, opens the page with that
    study's runs already read.
    "Your report" is the form that sends in a report of your own: a Word document,
    a PDF, an Excel workbook or plain text. Your browser takes the text out of the file and shows
    it to you with its headings, lists and tables drawn: a report written in Markdown, a Word
    document, a PDF page by page, a workbook sheet by sheet. Only that
    text is sent, after a code mailed to your email address confirms the
    address. In a Word document, a raised number is written after a ^ and a lowered one after a _
    (10^-3, x_1), a fraction of an equation as 12/4, and a text box is read once. A language model reads it, and each calculation it asks for runs in your browser, as
    a row of a table added when the calculation starts. The page goes to that table when the review
    starts, keeps the line that says what is happening on the screen as rows are added, and brings
    the review to the screen when it is ready; if you scroll to another part of the page, it leaves
    you there. An answer of the relay that does not reach your browser, or that is cut off on its
    way, is asked for again, and a request that gets no answer is given up and made again, so a
    phone that changes network or sleeps does not end the review, and the page keeps the screen on
    while a review runs, where the browser can. A phone or a tablet that shows another app
    freezes the page and closes its connection: the review goes on meanwhile, and when you come
    back the page asks for its answer at once, as often as you leave, and reports no failure. A
    connection can also end with no sign of it: the answer is ready on the server and never
    comes. The page hears that the answer is ready, and asks for it again within a few seconds.
    "Stop", beside the time waited, ends a review while it runs: the calculation that
    runs is ended, the language model is asked nothing more, and the page says "You stopped the
    review", in plain ink, since nothing failed. A review you stopped is given back as any that
    ended with no review. A review that was finished at the moment you stopped it is drawn all the
    same. A
    page that is loaded again, or that a phone put
    away and brought back, carries on with its review: the tab keeps the report's text and the
    calculations so far until the review ends. One tab makes a review: a copy of the tab leaves
    it to the first. If Python stops in the browser, it is started again and asked once more; the
    review stops when it keeps failing. A tool that draws a chart installs what it draws with
    the first time it is called, and the status line says so. For each number of the report, the check compares the figures the reviewer copied
    with the tool's: a number called reproduced that is not, to the decimals printed, is refused. A review that its check refuses is
    corrected part by part, not written again whole, and the status line names the part. The
    review is drawn when it passes its check, with its verdict, a button that opens the runs in Factorial, the Python code that
    reproduces every computed number, and the record of the calls to keep. The button names each factor whose units had
    to be worked out, or are not known, from what the review recorded. A document with no designed
    experiment in it, a production schedule for one, gets a short review headed "No designed
    experiment to review": no tool is run, and the table of calculations says so. The review's headline is drawn in
    the colour of its most serious finding: red when the conclusions or the plan do not hold, ochre when they hold with
    limits, plain ink when only the document has errors to fix, and green when nothing was found. It
    says no more than the review did. A conclusion marked not supported, or a check marked a
    problem, counts as a finding does. A review that judged no conclusion, as every review by fixed
    rules, does not say that the conclusions hold, and one with a check left unanswered does not say
    that the design is sound: these are in plain ink. Numbers of a report that were not reproduced are
    said so in the headline, in ochre. An address has one review a
    day. One that ended with no review is given back, twice a day at most, and always when the
    language model never answered: the page then says
    that you can ask for a new code and send the report again. The site keeps nothing of the report. A box, "Keep
    me up to date", is not ticked until you tick it: we then keep your email address, and nothing else, to
    tell you when Second opinion changes; a backup keeps it 30 days after you come off the list. An address that has had its review of the day is told so when it asks for its code, under the
    address, and is mailed no code. Between the two lists and the form, a shaded box folded to one line says how many reviews were
    made in the past week: the reviews that passed their check in the seven days before today. It appears
    from the first review on. Opened, it gives "What the reviewer skill has done so far" in four numbers: the
    reports reviewed, the total cost in dollars, the median time per tool call in
    milliseconds, and how many of the reports' numbers the tools recomputed. A week with no review heads the
    box with that title instead. Under the form, three charts of the calculations follow, each
    with its running total: a Pareto chart of the tools that were called, a Pareto chart of
    how the calls ended, and a histogram on its side of how long a call took, in ten bins. A
    tool's name opens its code. The counts are a day behind, and appear from 5 reviews on. A note gives the day the
    statistics start from, and says that they are recorded only on our server, with no report. The form is off,
    under "Not open yet", until the site's server takes reports. At its
    side are three made-up reports with faults put there on purpose: a plan, a set of results,
    and a finished analysis. Each opens as it was stored, at once: the report, the record of the
    review's calculations, and the review. One button runs the calculations again in your own
    browser. A table then shows each one as it happens: its step, the tool, what the tool does,
    the time it started, how long it took in milliseconds, and how it ended. Rows known from the
    start wait in grey and turn to black, or to white in the dark mode, as each runs. A review
    whose numbers do not match what the calculations gave is not drawn, and the page says why.
    Feedback is in the page's top line, as in the app, and the review ends with a ninth section,
    "Tell us what you think of this review", whose button opens Feedback on the topic "A result".
    A report sent from here names the build and which review is on show (an example by its name,
    or "your report"), and holds no word of a report. Its screenshot, which you see before
    you press Send and can leave out, shows the page with the report's review. The Python code
    that reproduces a review begins with the list of what it needs, so `uv run
    reproduce_review.py` installs that release of the package and runs the code in one command.
    In a review of your own report, each row also says why the reviewer skill makes that
    calculation, in one sentence of its own: what in your report it checks.
    A row is shaded by how its calculation stands: ochre while it runs, green once it is done, red
    when it failed, and grey when you stopped the review while it ran. A tool that is called again does not repeat its line: its row says which step
    it is like and what it changed ("As step 2, with other settings"), so no two rows read the
    same. "View result", under a row's status, opens the row: what the reviewer skill asked the
    tool to compute, beside what the tool computed, each laid out and colored as JSON, with the
    tool's name a link to its code. A run of a design is one line, and a matrix one line for each
    of its rows. While a review is made, the last calculation to end is open, to read while the
    next is awaited; it closes when the next has ended, and a row you open or close yourself
    stays as you left it. While a review runs, its status line is shaded ochre. While the page
    waits for the language model, the status line counts
    the time waited, each second, and says what the model is writing: its next step, the input
    of a calculation and the tool it is for, or the review and which of its parts it has
    reached, with the number of characters written so far. The review reads as blocks one under the other, each as wide as the page: only
    a table of runs is a table, so on a phone no column is squeezed and a swipe moves the page.
    A tag in the review, such as T1 or aliasing, names a calculation, a table or a check: press it
    and the page goes to what it names, which is ringed. A line above the review says so.
    The last part, folded away until you open it or follow a link to it, gives the commands
    that run the reviewer skill on your own computer with the assistant you choose. "Reviewer
    skill", where the page first says it, is such a link, and in that part it opens the skill's
    code; the
    instruction ends with the name of the file you chose in the form, and with
    "<name of your file>" until you choose one.
- **Search engines and language models find its pages.** The site lists each of its pages for
  a search engine, and says what Factorial does for a language model that is asked about it.
  - *Details:* `sitemap.xml` holds the address of each page, the page of each field and of
    each book in the catalog among them, and `robots.txt` names it. `llms.txt` holds the
    opening of this document and its points "In one minute", then each page with its own
    description. The build writes all three from the pages it has just built.

## The fine print

### Limits

*How many factors, runs and responses a study holds.*

| What | Most |
|---|---|
| Factors in a study | 40 |
| Factors whose interactions are modeled | 12 |
| Coefficients in the model of an optimal design | 91 |
| Responses in a study | 5 |
| Levels of a categorical factor | 8 |
| Limits on the settings | 8 |
| Blocks in a design the app makes | 8 |
| Blocks in runs as given | 32 |
| Replicates of each run | 10 |
| Runs in a table of your own | 2,000 |
| Columns in a table of your own | 60 |
| Runs of a space-filling design | 200 |
| Runs of an OMARS design | 41 |
| Runs at each level of a one-factor study | 50 |
| Points along a curve | 1,000 |
| Components of a mixture | 6 |
| Factors of a mixture with process variables | 8 |
| Units tested in each run of a pass and fail result | 100,000 |

The first visit takes longest, as Python and its packages are fetched. In Chromium the app
was ready in about 11 seconds on a first visit and about 8 seconds after (Nov 2026).

### More in the Python library

*The limits above are the app's own. The library it runs has more designs and analyses.*

Factorial is one way to use `process-improve`, the Python library that it runs in your
browser. The app keeps a study small enough for a web page to stay quick, so its limits are
not the library's. A full factorial takes up to 7 factors in the app, and up to 15 in Python,
with `pip install process-improve`.

Each design the library makes, by the name its `generate_design` takes, with what the library
takes for it and what the app takes:

| Design | In the library | In the app |
|---|---|---|
| `full_factorial` | 1 to 15 factors | 1 to 7 factors |
| `fractional_factorial` | 3 factors or more | 3 to 24 factors |
| `plackett_burman` | 1 factor or more | 2 to 40 factors |
| `box_behnken` | 3 factors or more | 3 to 7 factors |
| `doehlert` | 2 factors or more | Not in the app yet. [Request it](https://factori.al/?request=doehlert). |
| `regular_simplex` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=regular_simplex). |
| `koshal` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=koshal). |
| `three_level_screening` | 1 to 13 factors | Not in the app yet. [Request it](https://factori.al/?request=three_level_screening). |
| `ccd` | 2 factors or more | 2 to 7 factors |
| `dsd` | 3 factors or more | 3 to 40 factors |
| `omars` | 3 factors or more | 3 to 5 factors |
| `omars_ilp` | 3 to 15 factors | Not in the app yet. [Request it](https://factori.al/?request=omars_ilp). |
| `d_optimal` | 1 factor or more | 2 to 40 factors |
| `i_optimal` | 1 factor or more | 2 to 40 factors |
| `a_optimal` | 1 factor or more | 2 to 40 factors |
| `e_optimal` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=e_optimal). |
| `g_optimal` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=g_optimal). |
| `k_optimal` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=k_optimal). |
| `alias_optimal` | 2 factors or more | Not in the app yet. [Request it](https://factori.al/?request=alias_optimal). |
| `mixture` | 2 components or more | 3 to 6 components |
| `mixture_screening` | 3 components or more | Not in the app yet. [Request it](https://factori.al/?request=mixture_screening). |
| `simplex_centroid` | 2 to 15 components | Not in the app yet. [Request it](https://factori.al/?request=simplex_centroid). |
| `extreme_vertices` | 2 components or more | Not in the app yet. [Request it](https://factori.al/?request=extreme_vertices). |
| `taguchi` | 1 to 42 factors | 2 to 40 factors |
| `main_effects_plan` | 1 to 231 factors | Not in the app yet. [Request it](https://factori.al/?request=main_effects_plan). |
| `supersaturated` | 4 factors or more | Not in the app yet. [Request it](https://factori.al/?request=supersaturated). |
| `go_ssd` | 2 factors or more | Not in the app yet. [Request it](https://factori.al/?request=go_ssd). |
| `latin_hypercube` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=latin_hypercube). |
| `maximin_lhs` | 1 factor or more | 2 to 8 factors |
| `uniform` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=uniform). |
| `sobol` | 1 factor or more | 2 to 8 factors |
| `halton` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=halton). |
| `maximin` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=maximin). |
| `audze_eglais` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=audze_eglais). |
| `maximum_entropy` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=maximum_entropy). |
| `imse` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=imse). |
| `maxpro` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=maxpro). |
| `clustered_maxpro` | 1 factor or more | Not in the app yet. [Request it](https://factori.al/?request=clustered_maxpro). |

Where the library takes a number of factors or more, it sets no most of its own. The number
of runs, and the time a search takes, are what limit a design then. In the app an optimal
design is made for a model of up to 91 coefficients. In Python its model is as large as its
runs can estimate.

The library also does what the app leaves out:

- **Results of other kinds.** An amount that is always positive and whose spread grows with
  its size, and a pass and fail result whose number tested differs from run to run. The app
  fits a pass and fail result with the same number tested in each run, and a count.
  - *Details:* A generalized linear model: `analysis_type="glm"` with `family="gamma"`, or
    with `trials` as one number for each run.
- **Recipes with process settings.** The parts of a recipe beside factors such as a
  temperature, in one design, and a recipe of more than 6 parts.
  - *Details:* Mixture components and process factors given to `generate_design` together.
    In the app, leave one part of the recipe out, as it is what the others leave, and choose
    an optimal design; where two or more parts stay, a limit holds their sum. The app says so
    when a mixture design is given a process setting.
- **Sources of variation.** How much of the spread in a result comes from the batch, the
  operator or the measurement.
  - *Details:* `variance_components`, and `multistratum_anova` for runs made in groups; each is
    a tool for the MCP server too.
- **Experiments on a computer model.** A fit that passes through every run, for a simulation
  that gives the same answer each time.
  - *Details:* A Gaussian process: `fit_gaussian_process`, a tool for the MCP server too.

### What it does not do

*Said plainly, so that nobody has to find out.*

The app does not have these, so do not describe it as having them.

- Accounts, sign-in, shared workspaces, or a record of who changed what. There is no server
  to hold them.
- Supersaturated designs ([#1225](https://github.com/kgdunn/process-improve/issues/1225)).
  The library makes them: see [More in the Python library](#more-in-the-python-library).
- An assistant inside the app that turns a typed description into a brief
  ([#1224](https://github.com/kgdunn/process-improve/issues/1224)). An assistant of your own
  can do it, and end with a link that opens the brief here: see
  [Easy to use](#easy-to-use).
- A guided plan for a whole campaign of studies
  ([#1226](https://github.com/kgdunn/process-improve/issues/1226)).
- A way to work with JavaScript turned off: it is what starts Python in the browser. With it off,
  the app, the design catalog, the concept map, the multivariate workbench and Second opinion
  each say so and how to turn it on, rather than wait for ever.
- A language other than English.
- Every automated test in every browser. The tests of the pages run in Chromium. Those of the
  forms, the run sheet, the layout and Second opinion run in WebKit too, which is Safari's
  engine. None run in Firefox.
