- **Second opinion: a page of the browser app that runs a review where the reader can watch it** (`web/review/`,
  served at `review/`). It opens a made-up report with its review, runs each of the review's tool calls in the
  browser's own Python, and shows them in a table as they happen: the step, the tool, what the tool does in seven to
  ten words, the time it started, how long it took in milliseconds and how it ended. The review is checked against
  what the calls gave in the browser and drawn when the last one ends, with the Python that reproduces it, the link
  that opens its runs in Factorial and the record of the calls. The page does not read a reader's own document yet.
