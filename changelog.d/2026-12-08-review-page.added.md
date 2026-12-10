- **Second opinion: a page of the browser app for a review of a report of a designed experiment** (`web/review/`,
  served at `review/`). It opens on the form that sends in a report of your own: a Word document, a PDF, an Excel
  workbook or plain text. The browser takes the text out of the file and shows it, and only the text is sent, after
  a code mailed to the reader's address confirms it. The site's server passes the text to a language model, which
  Anthropic runs; each tool the model calls runs in the browser's own Python, as a row of a table that shows the
  step, the tool, what the tool does in seven to ten words, the time it started, how long it took in milliseconds
  and how it ended. The review is drawn when it passes its check in the browser, with the Python code that
  reproduces it, the link that opens its runs in Factorial and the record of the calls. A box on the form, ticked until the reader unticks it, lets the
  server keep the report's text, its tool calls and its review as a test case, with no address. The page shows what
  the reviewer has done so far: the reports it reviewed, their total cost in dollars, the median time per tool call
  and the numbers the tools recomputed, as four numbers; a histogram of how long a call took; and two Pareto charts of the
  tool calls, one by tool
  (each name opens the tool's code) and one by how the calls ended. The form is off
  until the site's server takes reports. At its side are three made-up reports, a plan, a set of results and a finished
  analysis, each stored with its review and the record of the review's tool calls, so opening one starts no Python
  and asks no language model; one button runs an example's calculations again in the browser. The page also gives
  the commands that run the reviewer on a computer of your own.
