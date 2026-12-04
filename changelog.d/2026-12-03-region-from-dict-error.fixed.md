- **`DesignRegion.from_dict` says what a region is when it is given something else.** A dict without its list of
  factors raised `KeyError: 'factors'`, which reached the caller of a tool as the error `'factors'`. It now raises
  `ValueError`, with the form of a region and what was given.
