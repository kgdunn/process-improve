- **Second opinion: the server's record of the tool calls, in Postgres** (`deploy/factorial/review_postgres.py`).
  A daily job on the site's server copies the review relay's journal into a Postgres container of its own, which
  has no network. Two tables hold what the journal holds and no more: a row for each review and a row for each
  tool call, with no address and no word or number of a report. Two views answer the first questions:
  `tool_statistics` gives each tool's calls, the percent that ended well and its median time, and `tool_order`
  gives which tool follows which within a review. The job adds each line once, so it can run any number of times,
  and the relay, which answers the network, holds no database password. `setup.sh` installs the job and starts
  nothing; the container is started by hand, once (`deploy/factorial/README.md`, "The journal in Postgres").
