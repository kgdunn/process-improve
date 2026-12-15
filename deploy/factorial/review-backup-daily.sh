#!/bin/sh
# Copy Second opinion's journal and its list of updates off the server, once a day.
# setup.sh installs this as /etc/cron.daily/factorial-review-backup. It does nothing until its settings, a file only
# root reads, name the folder and hold the key of a user that may only write there (README.md, "The backup").
# The folder's bucket keeps each older copy 30 days, as factori.al's pages say: that is the bucket's rule, not this
# script's. cron mails what went wrong. The two arguments are for the tests.
set -eu
settings=${1:-/etc/factorial/review-backup.env}
state=${2:-/var/lib/factorial-review}
[ -s "$settings" ] || exit 0
set -a
. "$settings"
set +a
PATH="$PATH:/snap/bin" # Ubuntu's aws-cli snap puts aws there, which cron's PATH leaves out
for name in reviews.jsonl updates.jsonl; do
    [ -f "$state/$name" ] || continue # no review yet, or nobody has asked for updates
    aws s3 cp --only-show-errors "$state/$name" "$REVIEW_BACKUP/$name"
done
