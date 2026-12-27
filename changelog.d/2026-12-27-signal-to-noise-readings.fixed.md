- **`signal_to_noise` refuses readings that its ratio has no meaning for.** Readings of -5 and -5.1 scored 14.06 dB for
  larger is better, as 5 and 5.1 do. A negative reading, a 0 for `"larger"`, readings that are all 0 for `"smaller"` and
  readings that do not vary for `"nominal"` are now errors that name the setting; the last three gave an infinite
  ratio. In the browser app a setting with a negative result shows no ratio.
