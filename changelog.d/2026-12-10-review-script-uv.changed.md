- **The Python code that reproduces a review installs what it needs.** The script that
  `python -m process_improve.review code` writes, and that every review carries, now begins with its own list
  of what it needs (inline script metadata, PEP 723): the release of `process-improve` that made the review and
  the Python versions that release runs on. `uv run reproduce_review.py` then makes an environment with that
  release and runs the script, in one command. `pip install` and `python reproduce_review.py` work as before.
