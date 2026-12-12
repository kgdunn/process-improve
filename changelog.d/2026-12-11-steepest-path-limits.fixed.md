- **`steepest_path` takes limits with a coding that runs from high to low.** A model whose `factor_coding`
  gives a factor's low above its high (a factor that falls as its coded setting rises) raised a validation error
  as soon as the path had any `constraints`. (#798)
- **`steepest_path` takes an equality of up to 500 characters.** An equality was rewritten about 14 characters
  longer before it was read, and more where it was written without spaces, so one within the 500 characters a
  limit may have was refused as longer than that. (#798)
