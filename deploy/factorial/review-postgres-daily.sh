#!/bin/sh
# Add each day's lines of Second opinion's journal to Postgres, if its container runs.
# setup.sh installs this as /etc/cron.daily/factorial-review-postgres; review_postgres.py says what is added.
# Its one line of success is dropped, so cron mails only what went wrong.
exec /usr/local/bin/factorial-review-postgres > /dev/null
