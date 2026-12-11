- The reviewer (`process_improve.review`): a computed value takes a `key`, the keys and
  list positions of the value in its call's output (`["effects", "Temperature"]`). The
  checker reads the value there, and the reproduction code compares that number. Without a
  key, the checker now refuses a number the output holds at more than one place, and lists
  the places: before, it took the number from anywhere in the output, so a 1 matched 59
  numbers of one call. The three worked examples give the key of every number. A review written
  before this change is refused where it gives such a number without its key.
