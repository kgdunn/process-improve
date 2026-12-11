- `compare_designs`, its tool and the `"power_curve"` plot take `sigma_known`, as `evaluate_design` does: with the
  noise given from past records, each test of the power reads the normal, so a saturated design has a power and a
  curve too. The `power` metric records the choice as `power_sigma_known`, and `screening_power` as its
  `sigma_known` (#1679).
