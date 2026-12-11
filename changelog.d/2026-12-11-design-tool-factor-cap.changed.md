- The tools `generate_design`, `write_run_sheet`, `read_run_sheet`, `recommend_strategy`,
  `recommend_next_step` and `suggest_next_runs` take at most 1,000 factors, the most columns
  `analyze_go_ssd` takes. A longer list is refused at the tool's input schema; before, it was built, and
  a group-orthogonal supersaturated design for about 10,000 factors took some 415 MB (#1819).
