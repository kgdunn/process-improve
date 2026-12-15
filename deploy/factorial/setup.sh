#!/bin/sh
# Prepare factori.al's server for deploys from GitHub Actions. Run it once, as root, from a copy
# of this folder, with the deploy key's public half (README.md, "Setting it up, once"):
#
#     sudo sh factorial-setup/setup.sh factorial-setup/factorial_deploy.pub
#
# Running it again is safe: it creates what is missing and replaces the files it installs.
# It changes nothing in /etc/caddy/Caddyfile: it ends by saying what is left to do there, if anything.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
key=${1:?usage: sudo sh setup.sh <the deploy key, .pub>}
grep -q '^ssh-ed25519 ' "$key" || { echo "$key is not an ed25519 public key" >&2; exit 1; }
python3 -c 'import tarfile; tarfile.data_filter' 2>/dev/null \
    || { echo "python3 has no tarfile data filter: the deploy command needs Python 3.12 or later" >&2; exit 1; }

# What is left to do for Caddy, said at the end. $1: the Caddyfile. $2: "same" when the site's block
# installed here is the one Caddy already had. A reload asks Caddy through its admin endpoint, so a
# Caddyfile that turns the endpoint off (admin off) takes a restart instead.
caddy_next() {
    how=reload
    if grep -Eqs '^[[:space:]]*admin[[:space:]]+off' "$1"; then how=restart; fi
    if ! grep -qs '^[[:space:]]*import /etc/caddy/factorial.caddy' "$1"; then
        echo "Next, in $1, replace the whole factori.al { ... } block with:"
        echo "    import /etc/caddy/factorial.caddy"
        echo "then:"
    elif [ "$2" = same ]; then
        echo "Caddy already serves the site with this block: nothing to do there."
        return
    else
        echo "The site's block for Caddy changed. For Caddy to read it:"
    fi
    echo "    sudo caddy validate --config $1 && sudo systemctl $how caddy"
    if [ "$how" = restart ]; then
        echo "(a restart, since this Caddyfile turns the admin endpoint off: the server's other sites drop for a second)"
    fi
}

# Whether the review relay's settings ($1) give it a day's budget above 0, such as 5 or 0.50: at 0, or with
# none, Second opinion is closed.
review_budgeted() {
    grep -Eqs '^REVIEW_DAILY_DOLLARS=[0-9.]*[1-9]' "$1"
}

# The account the deploy key logs in as. It has no password; sshd.conf gives it one command.
id factorial >/dev/null 2>&1 || useradd --system --create-home --shell /bin/sh factorial

# The site: a folder per build, and the link `current` that Caddy serves, which the deploy switches.
install -d -o factorial -g factorial -m 755 /srv/factorial /srv/factorial/releases

# The deploy key's one command, and the usage report.
install -o root -g root -m 755 "$here/factorial_deploy.py" /usr/local/bin/factorial-deploy
install -o root -g root -m 755 "$here/usage.py" /usr/local/bin/factorial-usage

# Each finished day's counts of use, kept after the access log forgets the day: numbers, and nothing of a
# reader's (usage.py, --keep). The job runs once a day; run-parts skips a name with a dot in it.
install -d -o root -g root -m 755 /var/lib/factorial
install -o root -g root -m 755 "$here/usage-daily.sh" /etc/cron.daily/factorial-usage

# The readers of each of the last 90 days, numbers alone, which the footer of every page draws: written each hour,
# and served as https://factori.al/usage.json (usage.py, --public). Written once now, so Caddy has a file to serve.
install -d -o root -g root -m 755 /var/lib/factorial/public
install -o root -g root -m 755 "$here/usage-hourly.sh" /etc/cron.hourly/factorial-usage-public
/etc/cron.hourly/factorial-usage-public || echo "No usage.json yet: there is no access log to count. The hourly job writes it."

# The deploy key, where only root can change it, and restricted again on its own line.
install -d -o root -g root -m 755 /etc/ssh/authorized_keys
printf 'restrict %s\n' "$(cat "$key")" > /etc/ssh/authorized_keys/factorial
chmod 644 /etc/ssh/authorized_keys/factorial

# sshd reads the new block only once the whole configuration checks out, so a mistake here
# cannot lock anyone out.
install -o root -g root -m 644 "$here/sshd.conf" /etc/ssh/sshd_config.d/factorial.conf
sshd -t
systemctl try-reload-or-restart ssh

# Caddy: the site's block, and its access log. Caddy writes the log as the caddy account, so it
# is made here, owned by caddy: `sudo caddy validate` would otherwise make it root's, and Caddy
# could then not open it.
if cmp -s "$here/factorial.caddy" /etc/caddy/factorial.caddy; then block=same; else block=changed; fi
install -o root -g root -m 644 "$here/factorial.caddy" /etc/caddy/factorial.caddy
[ -d /var/log/caddy ] || install -d -o caddy -g caddy -m 750 /var/log/caddy  # other sites may log there too
touch /var/log/caddy/factorial-access.log
chown caddy:caddy /var/log/caddy/factorial-access.log
chmod 640 /var/log/caddy/factorial-access.log

# The feedback relay and its unit. Its settings and the SMTP password are made once, empty, where
# only root can read them, and kept after that: running this again never touches what was filled in.
install -o root -g root -m 755 "$here/feedback_relay.py" /usr/local/bin/factorial-feedback
install -o root -g root -m 644 "$here/factorial-feedback.service" /etc/systemd/system/factorial-feedback.service
install -d -o root -g root -m 700 /etc/factorial
[ -e /etc/factorial/feedback.env ] || install -o root -g root -m 600 "$here/feedback.env.example" /etc/factorial/feedback.env
[ -e /etc/factorial/smtp-password ] || install -o root -g root -m 600 /dev/null /etc/factorial/smtp-password

# Second opinion's review relay and its unit. It is the one program here that needs more than Python's own
# library: the SDK of the model's maker, at one version, in a folder of its own (/opt/factorial-review) that the
# relay alone runs from. Its settings and the model's key are made once, where only root can read them, and kept.
# Without the SDK the relay stays off and the rest of the site is set up all the same.
review_sdk="anthropic==2.18.0"
install -o root -g root -m 755 "$here/review_relay.py" /usr/local/bin/factorial-review
install -o root -g root -m 644 "$here/factorial-review.service" /etc/systemd/system/factorial-review.service
[ -e /etc/factorial/review.env ] || install -o root -g root -m 600 "$here/review.env.example" /etc/factorial/review.env
[ -e /etc/factorial/model-key ] || install -o root -g root -m 600 /dev/null /etc/factorial/model-key
review_python=/opt/factorial-review/bin/python
if "$review_python" -m pip freeze 2>/dev/null | grep -qx "$review_sdk"; then
    sdk=installed
elif python3 -m venv /opt/factorial-review \
    && "$review_python" -m pip install --quiet --no-cache-dir --disable-pip-version-check "$review_sdk"; then
    sdk=installed
else
    sdk=missing
fi

# Second opinion's journal in Postgres: a daily job adds the journal's new lines to a Postgres that runs in a
# container with no network (review-postgres.compose.yml). Installing it starts nothing: the container is started
# by hand (README.md, "The journal in Postgres"), and the job does nothing until it runs. Postgres wants a password
# to start with, which nothing uses afterwards: it is made once, at random, where only root can read it.
install -o root -g root -m 755 "$here/review_postgres.py" /usr/local/bin/factorial-review-postgres
install -o root -g root -m 755 "$here/review-postgres-daily.sh" /etc/cron.daily/factorial-review-postgres
install -o root -g root -m 644 "$here/review-postgres.compose.yml" /etc/factorial/review-postgres.compose.yml
if [ ! -s /etc/factorial/review-postgres.env ]; then
    (umask 077; printf 'POSTGRES_PASSWORD=%s\n' "$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')" > /etc/factorial/review-postgres.env)
fi

# Its backup: a daily job copies the journal and the list of updates off the server, once its settings name
# where (README.md, "The backup"). They hold a key, so the file is made empty, for root alone.
install -o root -g root -m 755 "$here/review-backup-daily.sh" /etc/cron.daily/factorial-review-backup
[ -e /etc/factorial/review-backup.env ] || install -o root -g root -m 600 /dev/null /etc/factorial/review-backup.env

# The encrypted study locker and its unit. It needs no settings: systemd gives it /var/lib/factorial-study-locker,
# where it keeps the encrypted lockers, and nothing else to write to.
install -o root -g root -m 755 "$here/encrypted_study_locker.py" /usr/local/bin/factorial-study-locker
install -o root -g root -m 644 "$here/factorial-study-locker.service" /etc/systemd/system/factorial-study-locker.service
systemctl daemon-reload
systemctl enable --quiet factorial-study-locker
systemctl restart factorial-study-locker
# The feedback relay, if already set up, is restarted, so it runs the copy just installed; else it waits for its settings.
if grep -q '^FEEDBACK_TO=.' /etc/factorial/feedback.env; then
    systemctl enable --quiet factorial-feedback
    systemctl restart factorial-feedback
    feedback="The feedback relay runs the copy just installed."
else
    feedback="The feedback relay waits for its settings: fill in /etc/factorial/feedback.env and
/etc/factorial/smtp-password (README.md, \"Feedback\"), then: sudo systemctl enable --now factorial-feedback"
fi
# The review relay runs once it has a day's budget above 0. Until then Second opinion is closed, and the page says
# so with no relay to ask. Without its SDK the relay cannot start, so it is stopped.
if [ "$sdk" = missing ]; then
    systemctl disable --quiet --now factorial-review 2>/dev/null || true
    review="The review relay is off: $review_sdk could not be installed in /opt/factorial-review. Install
python3-venv, check that the server reaches pypi.org, and run this again."
elif review_budgeted /etc/factorial/review.env; then
    systemctl enable --quiet factorial-review
    systemctl restart factorial-review
    review="The review relay runs the copy just installed."
else
    systemctl try-restart factorial-review
    review="The review relay waits for a day's budget: put the model's key in /etc/factorial/model-key and set
REVIEW_DAILY_DOLLARS in /etc/factorial/review.env (README.md, \"Second opinion\"), then:
sudo systemctl enable --now factorial-review"
fi

echo
echo "$feedback"
echo "$review"
echo "The encrypted study locker runs the copy just installed."
echo
echo "Done."
caddy_next /etc/caddy/Caddyfile "$block"
echo
echo "The value of the GitHub repository variable FACTORIAL_KNOWN_HOSTS:"
printf 'factori.al %s\n' "$(cut -d' ' -f1,2 /etc/ssh/ssh_host_ed25519_key.pub)"
