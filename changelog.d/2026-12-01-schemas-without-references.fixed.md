- **Every tool's input schema is written out in full, with no `$ref`.** The five tools of the multivariate
  workbench (`mva_open`, `mva_fit`, `mva_explain`, `mva_predict`, `mva_script`) described their nested inputs
  once, under `$defs`, and pointed to them. Microsoft Copilot Studio leaves out a tool whose input uses such a
  reference, so an agent there would not have seen them. The schema written in place says the same thing, and
  each tool refuses the same inputs as before.
