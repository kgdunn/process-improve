- `move_doehlert` refuses a move that takes a factor used only from some amount up (`min_when_used`) off
  zero, as such a factor's range starts at 0; it used to return a design with that factor's range moved (#1373).
