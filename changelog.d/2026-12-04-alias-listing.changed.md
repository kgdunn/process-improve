- **`evaluate_design(metric="alias_structure")` lists each set of aliased effects once**, under its lowest-order
  member, and lists interactions of up to three factors (#1595). A 2^(5-2) with `E=-AC` now gives
  `A = BD - CE`, where it gave `A = BD + -CE + -ABCDE`, and no longer repeats `BD = A + ...` under the
  interaction. The new `max_alias_order` argument (also on the `evaluate_design` tool) sets how many factors an
  interaction in a chain may have.
- **Words of factors with names longer than one letter are joined with `:`**: a generator is written
  `Time=Temp:Feed:Speed`, not `Time=TempFeedSpeed`, in `generators_used`, the defining relation, the alias
  chains and the words confounded with blocks. One-letter names keep the textbook form (`D=AB`). Both forms,
  and `*`, are read as input. A design given as runs now writes its chains in the same form as one given with
  its generators (`AB`, not `A:B`).
