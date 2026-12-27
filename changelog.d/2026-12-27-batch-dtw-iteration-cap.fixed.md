- **`batch_dtw` stops at `maximum_iterations`, and says when the weights had not settled.** It ran one iteration more
  than asked (4 for a maximum of 3), and returned an alignment that had not converged without a word. It now gives a
  `RuntimeWarning` with the last change of the weights (#1984).
