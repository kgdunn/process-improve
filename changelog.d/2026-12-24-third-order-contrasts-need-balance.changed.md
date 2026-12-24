- **`third_order_contrasts` refuses a design whose slopes hold another term.** The contrast is 0 on a surface that is
  exactly second order, and it was not for a cube with a run lost or run twice: with one run lost it was -26.3, with a
  standard error of 0.76, which reads as a failure of the quadratic. Such a cube is now refused, as
  `curvature_contrast` refuses it, and so are a cube of resolution III (a small composite design), where a slope is
  aliased with the interaction of two other factors, and axial runs farther out on one side than on the other. A run
  with no response counts as lost (#1980).
