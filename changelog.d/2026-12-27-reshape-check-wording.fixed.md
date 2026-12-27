- **`reshape_to_long` and the tool `sensory_reshape_to_long` no longer say that their check finds a wrong column
  mapping.** The check shows that the reshape kept every score. A table with its product and attribute columns swapped
  passes it. The docstring, the tool's description and the recipe `sensory_intake` now say to look at the panelists,
  products and attributes of the result (#1983).
