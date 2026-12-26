- **`to_pseudocomponents` and `from_pseudocomponents` refuse a blend that does not add up.** A blend whose parts do
  not add up to `total` to within 1% of it, such as 0.5, 0.3 and 0.3 of 1 or proportions given with `total=100`, was
  converted with no message to values that are not a mixture. A `ValueError` now names the row, as `project_mixture`
  does. Pseudocomponents themselves add up to 1, whatever the `total`, and the 1% is of the blend they stand for, so
  what one conversion returns the other takes back. Thirds printed to two decimals, which add up to 0.99, are a
  blend for both, and now for `project_mixture` too, which refused them.
