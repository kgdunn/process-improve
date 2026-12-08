- **A skill that reviews a document about a designed experiment** (`skills/doe-reviewer/`). An agent reads a
  plan, a set of results or a finished analysis, checks the design and the analysis with the library's tools, and
  returns a report with a fixed structure: 13 design questions, each reported number as reproduced, different or
  not checked, and a verdict on each conclusion. Every number in the report comes from a recorded tool call, and a
  checker refuses a report that holds one that does not. The report ends with the Python that reproduces it and a
  link that opens the data in [Factorial](https://factori.al/). Each tool call is recorded with how it ended and how
  long it took, so a set of reviews says which tools a review needs, in what order, and where the library falls short.
