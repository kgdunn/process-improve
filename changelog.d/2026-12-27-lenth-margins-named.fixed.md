- **The plots of effects say which of Lenth's margins each line is, by which rule, and name an effect that the
  analysis's p-value judges otherwise.** An analysis gives each effect a simulated p-value, and the half-normal, Daniel
  and Pareto plots draw Lenth's own margin, which is wider: 2.57 pseudo standard errors for 15 effects, where the
  simulated 5% point is 2.16. An effect between the two was significant in the table and below the line on the plot,
  and nothing said why. The lines now read "ME, one effect (Lenth's t, α=0.05)" and "SME, all effects (...)", the title
  names such an effect, and `metadata["lenth"]` lists it. No line and no p-value moved (#1982).
