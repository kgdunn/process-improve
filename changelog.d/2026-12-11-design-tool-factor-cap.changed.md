- The design tools now refuse inputs that multiply the size of a design (#1819):
  - `generate_design`, `write_run_sheet`, `read_run_sheet`, `recommend_strategy`,
    `recommend_next_step`, `suggest_next_runs` and `create_simulator` take at most 1,000 factors, the
    most columns `analyze_go_ssd` takes. A group-orthogonal supersaturated design for 1,001 to 39,800
    factors is no longer built through a tool; one for about 10,000 factors took some 415 MB.
  - `generate_design` takes a `budget` of at most 10,000 runs and at most 50 center points and 50
    replicates; `recommend_next_step` at most 50 confirmation runs.
  - A run sheet and a simulated process take at most 50 responses.
  - A full factorial whose levels give more runs than `2 ** settings.max_factors_combinatorial`
    (32,768 by default) is refused, as one of that many two-level factors already was: two factors of
    700 levels each made 490,000 runs.
  - A `hard_to_change`, `very_hard_to_change` or `hard_limits` name that is not a factor is refused
    with the first ten unknown names and the first ten factors, and how many more of each: the
    message listed every name, so a long list gave a long message.
