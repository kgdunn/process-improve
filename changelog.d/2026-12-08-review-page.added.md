- **Second opinion: a page of the browser app for a review of a report of a designed experiment** (`web/review/`,
  served at `review/`). It opens on the form that sends in a report of your own (a Word document, a PDF or an Excel
  workbook, after a code sent to an email address); that form is not open yet, and says so. At its side are three
  made-up reports, a plan, a set of results and a finished analysis, each stored with its review and the record of
  the review's tool calls, so opening one starts no Python and asks no language model. One button runs an example's
  calculations again in the browser's own Python, and a table shows them as they happen: the step, the tool, what
  the tool does in seven to ten words, the time it started, how long it took in milliseconds and how it ended. The
  review is checked against what the calls gave in the browser and drawn when the last one ends, with the Python
  code that reproduces it, the link that opens its runs in Factorial and the record of the calls. The page also
  gives the commands that run the reviewer on a computer of your own.
