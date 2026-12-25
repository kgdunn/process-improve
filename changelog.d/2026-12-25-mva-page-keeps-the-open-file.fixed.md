- **A file that does not open leaves the multivariate page's table usable.** The page replaced the open file before
  it had read the new one, so after a broken CSV every fit and "Save project" of the table still on the page failed
  with the broken file's message ("Error tokenizing data"). The open file now stays open until the new one has
  given a table (#1976).
