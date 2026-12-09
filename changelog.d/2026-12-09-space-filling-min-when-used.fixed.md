- `"audze_eglais"`, `"maxpro"` and `"maximum_entropy"` designs with a factor that has a `min_when_used`
  are built. Their continuous search treated the box as plain and moved runs between 0 and the
  factor's minimum, so the design was refused once built. The search now runs only on a box with no
  constraint and no `min_when_used`, and the runs come from the region's sample. The box-only types
  (`"latin_hypercube"`, `"maximin_lhs"`, `"uniform"`, `"imse"`) are refused before they are built,
  with a message that names `min_when_used`.
