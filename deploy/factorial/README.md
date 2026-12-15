# factori.al

Factorial, the browser app in [`web/`](../../web), is served from https://factori.al/: plain
files on the server that ran the old kgdunn/factorial app, behind the same Caddy. Each push to
`main` builds the app and starts it in Chromium; once it passes, the `deploy-factorial` job in
[`docs.yml`](../../.github/workflows/docs.yml) sends that same build to the server, and
`check-factorial` runs the smoke tests against factori.al itself.

## How a deploy works

- The workflow logs in as `factorial` with a key that can run one command,
  [`factorial-deploy`](factorial_deploy.py), whatever it asks: upload a build, switch to it,
  roll back, or report which build is live. It cannot open a shell, copy files, or forward a
  port.
- Each build gets a folder, `/srv/factorial/releases/<commit>`, and the link
  `/srv/factorial/current` names the one Caddy serves. A switch is one rename of that link:
  a reader gets one build or the other, never a mix, and nothing restarts or reloads.
- A build must be the app built from the commit it is uploaded as (its `wheels/manifest.json`
  names it), and may hold only files and folders, inside its own folder.
- The last five builds stay on the server. **Actions → Factorial: roll back → Run workflow**
  switches back to the one before, or to a commit you name.

## The copy a reader's browser keeps

The app registers a service worker, [`web/sw.js`](../../web/sw.js), which serves a copy of the
page kept in the reader's browser, so it opens without a network. The worker holds no list of
files and no version, and reads none: the app's own files come from this server whenever it
answers, so a deploy or a roll back reaches a reader at their next visit as before, and only
files whose address names their version (the wheel's folder, Pyodide's release) are served from
the copy. The page itself makes the copy and drops what earlier builds left in it
([`web/offline.js`](../../web/offline.js)).

Should the worker ever serve a page wrongly, there is a way out that needs no fix to it. Build
the app with `--no-service-worker` and deploy that build:

```bash
uv run python scripts/build_web_app.py -o site --no-service-worker
```

Its `sw.js` is [`web/sw-retire.js`](../../web/sw-retire.js). A browser that has the worker asks
for `sw.js` again at the reader's next visit, whatever the page's own code does, and gets that
one: it deletes the copies and unregisters. The build's `wheels/manifest.json` says
`"service_worker": false`, so the page registers none again. A later build without the flag
brings the worker back. A roll back to a build from before the worker existed leaves a reader's
worker in place and harmless: it goes on fetching the app's files from the server.

The build asks PyPI once for the exact files of the packages the page installs on demand (plotly,
openpyxl), and writes their addresses into the manifest: the page then installs those files, and
asks no package index. A build that cannot reach PyPI says so and goes on without them; its page
installs the same pins through the index, and offers no copy of the charts and workbooks.

[`factorial.caddy`](factorial.caddy) sends everything under `wheels/<digest>/` with a year's
`Cache-Control`, since that folder's address changes with its contents. A server set up before
that rule covered the page's own Python as well as the wheel serves it correctly all the same,
revalidated at each visit: run `setup.sh` again, and then the command it ends with, to install the rule.

## What the server keeps

Usage, and the encrypted study of each locker, which it cannot read ([Lockers](#lockers)). Caddy writes one line per request to
`/var/log/caddy/factorial-access.log`: the time, the path, the status, the browser's
`User-Agent`, and the page that linked here. The reader's address is cut to its network
before the line is written (the first 24 bits of IPv4, 48 of IPv6), and lines are kept for
366 days, so a year can be set beside the one before. There are no cookies, no tracking script
and no database. A design shared by link
travels after the `#`, which a browser never sends, so no design reaches the log.

So that usage can be followed for longer than the log is kept, a daily job adds each finished
day's counts to `/var/lib/factorial/usage.csv`: a row a day of numbers (each page's views,
readers, Python starts, link previews), with no address, browser or path of anyone's in it.

The footer of every page draws how many readers each of the last 90 finished days had, then the
last 24 hours as the line's last point, with that count beside it: the last 24 hours rather than
today so far, which would start each day near nothing. An hourly job writes those numbers, and when they were written, to
`/var/lib/factorial/public/usage.json`, which Caddy serves as `https://factori.al/usage.json` in
place of the build's own, a file of no days. It reads the kept counts and a day or two of the log,
not a year of it:

```bash
sudo factorial-usage --public /var/lib/factorial/public/usage.json   # what the hourly job runs
```

The one exception is a report a reader sends with the app's Feedback button, and only when they
press Send: the relay emails it to the maintainer, and keeps no copy and no line of it
([Feedback](#feedback)). Its request is logged as any other, without its body. A reader who gives
an address gets a receipt of fixed text; to send an address at most one a day, the relay holds a
keyed hash of it in memory for a day.

The other exception is a study a reader shares in a locker: the encrypted study locker keeps it, encrypted in the
reader's browser with a key the server never holds ([Lockers](#lockers)). A locker's requests are logged
as any other, with neither their body nor the header that names the locker.

A third is installed and not yet open to readers: the text of a report sent to Second opinion. The review
relay sends it to a language model and keeps counts, and no word of it ([Second opinion](#second-opinion)).

```bash
sudo factorial-usage                        # the last 28 days, a row a day
sudo factorial-usage --days 90 --by week    # a row a week
sudo factorial-usage --days 366 --by month  # a year, a row a month
```

Each page has a column: the app (Home), the concept map (Map), the design catalog's pages
(Catalog), the multivariate page, About, the list of what Factorial does (Features), Second
opinion (Opinion), and any other page (Other). Readers are distinct networks and browsers in a
day, and over a week or a month their average a day; Python counts the app's worker starting
Python. The next two columns follow a reader through Second opinion: Codes counts the codes it
mailed, and Reviews the reviews it began. Opinion, Codes and Reviews, read left to right, say
where readers leave; how each review ended is in the relay's journal ("See what the reviewer
did", below). Rules counts the reviews that fixed rules wrote from a table of runs. Such a review
is made in the reader's browser and reaches no relay, so its page asks for one small file
(`/second-opinion/by-rule.txt`) as the review ends: the log holds that line, and nothing of the table.
Under the table, a
line of bars for each page shows its use over the period. Robots, link-preview fetchers and the deploy's own checks are not counted. Nor is a page the app
fetches for the copy it keeps for use without a network: a page is counted when a browser opens it.

Under the bars, the report says how long Python took to start, from opening the app to Python
ready: the median, and the time 9 in 10 starts took no longer than. As Python starts, the app's
worker asks factori.al for one small file (`/start.txt`), past every cache, at two steps:
`?installing` once Pyodide and its packages are loaded, and `?ready` as it says Python is ready.
Pyodide comes from jsDelivr, and a browser keeps the app's wheel for a year, so without these two
lines the log holds the end of no start. A request holds nothing of the reader.

The starts are timed apart by what the browser had to download:

- **First visit**: Pyodide and the process-improve wheel.
- **After a deploy**: the wheel alone, as the browser has Pyodide kept.
- **Returning**: nothing but the few small files every start reads. The time left is the
  browser's own work: starting Python, and unpacking and importing the packages.

The log says whether a start downloaded the wheel. With the wheel, a reader who had opened the
app before, in the log, is back after a deploy, and any other is on a first visit. A reader is a
network and a browser, so these two kinds are approximate: a reader back from another network,
or in a private window, is filed under the other.

Then it splits each start in three, at the worker's requests: the page, from opening it to the
worker reading `runtime.json`; Pyodide and its packages, from there to `?installing`; and
process-improve, from there to `?ready`. Each part's median is given, so the parts need not add
up to the median start.

```text
From opening the app to Python ready:
  First visit     median 8.0 s, 9 in 10 within 30.0 s, of 5
  After a deploy  median 5.0 s, 9 in 10 within 5.0 s, of 1
  Returning       median 2.5 s, 9 in 10 within 3.0 s, of 2

Where the time went, the median of each part (medians, so they need not add up to the one above):
  First visit     page 1.0 s, Pyodide 5.0 s, process-improve 2.0 s
  After a deploy  page 1.0 s, Pyodide 3.0 s, process-improve 1.0 s
  Returning       page 1.5 s, Pyodide 0.5 s, process-improve 0.5 s
```

A start is timed where the log holds it whole: a reader's opening of the app, then each of the
worker's three requests once, in that order, within 10 minutes. Two starts that overlap from one
network and browser (two tabs, a class behind one address) cannot be told apart, and neither is
timed; nor is Python started again on a page already open. A build before 11 December 2026 asked
for no such file: its starts are not timed.

Last, the report lists where readers came from: the site that linked here, as the browser names
it. Many apps open a link in a browser of their own that names no site, so a link you post can
name the place itself:

```text
https://factori.al/?ref=linkedin
https://factori.al/?example=worked&ref=newsletter
```

The report lists such visits as `?ref=linkedin`, apart from the rest. A tag is up to 24 letters,
digits, `-` or `_`, read in lower case; any other is not counted. Use a word for a place, never
one for each person: the report counts visits, not people. The app drops the tag from its
address once open, so a reload, or the address copied on, is not counted again.

A place is listed only for a reader whose browser went on to ask for the page's stylesheet or
scripts. That keeps referrer spam out: a robot that sends a made-up site as the page that
linked here, to be listed in reports like this one, asks for the page alone. Its page views are
still in the table. A robot that runs a whole browser would be listed.
The report reads the log for the days it holds and the kept counts for older days. It is the
`factorial-usage` that `setup.sh` installed: run `setup.sh` again to install a newer one.

## Setting it up, once

**1. The files and a deploy key**, on your machine, in a folder outside the repository so the
key cannot be committed (`~/process-improve` stands for your checkout):

```bash
mkdir -p ~/factorial-deploy && cd ~/factorial-deploy
git -C ~/process-improve fetch origin
git -C ~/process-improve archive origin/main deploy/factorial | tar -x --strip-components=1
ssh-keygen -t ed25519 -N '' -C 'github-actions@kgdunn/process-improve' -f factorial_deploy
cp factorial_deploy.pub factorial/
scp -r factorial deploy@factori.al:factorial-setup
```

The folder goes to `~/factorial-setup`, not `~/factorial`, where the old app is checked out.

**2. The server**, logged in as `deploy`:

```bash
sudo sh factorial-setup/setup.sh factorial-setup/factorial_deploy.pub
```

[`setup.sh`](setup.sh) makes the `factorial` account and `/srv/factorial`, installs
`factorial-deploy` and `factorial-usage` in `/usr/local/bin`, puts the key where only root can
change it, and installs the SSH block ([`sshd.conf`](sshd.conf)) once `sshd -t` accepts it.
It installs the site's Caddy block, [`factorial.caddy`](factorial.caddy), and makes its log
owned by Caddy. It installs the feedback relay and its unit, and makes the relay's settings files
once ([Feedback](#feedback)). It installs the encrypted study locker and its unit, and starts it ([Lockers](#lockers)).
It installs the review relay, its unit and the model's SDK (`python3 -m venv`, which needs the package
`python3-venv`, then `pip` from pypi.org), and leaves the relay off until it has a budget
([Second opinion](#second-opinion)). It ends by printing the value of `FACTORIAL_KNOWN_HOSTS` for step 5.
It needs the server's Python to be 3.12 or later, as Ubuntu 24.04's is. Running it again is safe.

**3. Check the key**, from your machine:

```bash
ssh -o IdentitiesOnly=yes -i ~/factorial-deploy/factorial_deploy factorial@factori.al status
```

It prints `live: none` and `kept:`: the key logs in, and runs the deploy command. Without
`status` it answers `refused: this key may only: ...`.

**4. Caddy.** In `/etc/caddy/Caddyfile`, replace the old app's whole `factori.al { ... }` block
(the one with `reverse_proxy`) with `import /etc/caddy/factorial.caddy`, then:

```bash
sudo caddy validate --config /etc/caddy/Caddyfile && sudo systemctl reload caddy
```

If the Caddyfile's global options turn the admin endpoint off (`admin off`), a reload cannot
reach Caddy: use `sudo systemctl restart caddy`, which drops the server's other sites for a
second too. `setup.sh` reads the Caddyfile and ends with the command of the two that works
there; run again later, it names a command only when the site's block changed. A deploy never
needs either. factori.al answers 404 until the first deploy.

**5. GitHub**, in the settings of kgdunn/process-improve:

- **Environments → New environment** `factorial`. Under deployment branches, allow `main`
  only. Add the environment secret `FACTORIAL_SSH_KEY`: the whole of
  `~/factorial-deploy/factorial_deploy`, the private half, from `-----BEGIN` to `-----END`
  and its line.
- **Secrets and variables → Actions → Variables → New repository variable**
  `FACTORIAL_KNOWN_HOSTS`: the line `setup.sh` printed, `factori.al ssh-ed25519 AAAA...`. It
  pins the server's host key, so the workflow refuses any other machine answering as
  factori.al. It has to be a repository variable: the deploy jobs read it to decide whether
  to run, before they enter the environment.

With the GitHub CLI, the secret goes in without copy and paste (the environment must exist):

```bash
gh secret set FACTORIAL_SSH_KEY --repo kgdunn/process-improve --env factorial < ~/factorial-deploy/factorial_deploy
```

Then delete the private key, `rm ~/factorial-deploy/factorial_deploy`: GitHub holds the copy
the workflow needs, and a new key is a rerun of steps 1 and 2. The deploy jobs are skipped
until `FACTORIAL_KNOWN_HOSTS` is set. The next push to `main` deploys; to deploy now, run
**Actions → Docs → Run workflow** on `main`.

The runners connect from GitHub's addresses, so SSH (port 22) has to stay open to the
internet, as it is now.

## Feedback

The app's Feedback dialog sends a reader's report to `https://factori.al/api/feedback`, and
Caddy passes it to [`feedback_relay.py`](feedback_relay.py), which emails it to the maintainer
through the email provider that sends the site's mail. Each report gets a reference, such as
`FB-7K3Q2M`, in the email's subject and on the reader's screen. When the reader gives an address,
the relay also sends it a receipt: fixed text with the reference, the topic and the day, and
nothing the reader wrote, at most one a day to an address. The relay listens on `127.0.0.1:8790`
only, as an account systemd makes for it at each start
([`factorial-feedback.service`](factorial-feedback.service)). It keeps nothing and logs no part
of a report, and it takes at most 10 reports an hour from one network, and sends at most 200
emails a day in all, reports and receipts together.

**Setting it up**, once, on the server, before the old app is retired: its mail settings are the
ones the relay needs, under the same names, in `/home/deploy/factorial/.env`. `setup.sh` made
the relay's two files, empty, where only root can read them.

```bash
sudo grep -E '^SMTP_(HOST|PORT|USER|FROM_EMAIL)=' /home/deploy/factorial/.env    # the old app's settings
sudo nano /etc/factorial/feedback.env    # copy those in, and set FEEDBACK_TO, the address reports go to
sudo sh -c "grep '^SMTP_PASSWORD=' /home/deploy/factorial/.env | cut -d= -f2- | tr -d '\n' > /etc/factorial/smtp-password"
sudo systemctl enable --now factorial-feedback
```

The relay reads `smtp-password` as it is, less a final line break: if the old `.env` quotes the
password, take the quotes off there. Then check that Caddy reaches the relay:

```bash
curl -s -o /dev/null -w '%{http_code}\n' -X POST -H 'Origin: https://factori.al' \
  -H 'Content-Type: application/json' -d '{}' https://factori.al/api/feedback
```

It prints `400`, a report the relay refused; `502` means the relay is not running, and
`sudo journalctl -u factorial-feedback` says why. Last, send a report from https://factori.al
with the Feedback button, and check that it reaches `FEEDBACK_TO`.

**A change to the relay** reaches the server only when `setup.sh` runs again, since the deploy
key cannot change it: from your machine, a fresh copy of this folder with the deploy key's
public half (step 1 without `ssh-keygen`), and then step 2, which restarts the relay.

```bash
cd ~/factorial-deploy && git -C ~/process-improve fetch origin
rm -rf factorial && git -C ~/process-improve archive origin/main deploy/factorial | tar -x --strip-components=1
cp factorial_deploy.pub factorial/
ssh deploy@factori.al rm -rf factorial-setup && scp -r factorial deploy@factori.al:factorial-setup
```

**On the server itself**, with the checkout at `~/process-improve`, nothing is copied over the
network, and the deploy key is read back from where `setup.sh` put it, so the key GitHub Actions
deploys with stays the one installed:

```bash
mkdir -p ~/factorial-deploy && cd ~/factorial-deploy && git -C ~/process-improve fetch origin
rm -rf factorial && git -C ~/process-improve archive origin/main deploy/factorial | tar -x --strip-components=1
sed 's/^restrict //' /etc/ssh/authorized_keys/factorial > factorial/factorial_deploy.pub
sudo sh factorial/setup.sh factorial/factorial_deploy.pub
```

Then send a report with the Feedback button: its email is written by the relay just installed.

## Lockers

The app's "Share this study", then "Work on it together", shares a study in a locker: a study that two
or more browsers keep in step (`web/locker.js`). Each browser encrypts the study with a key that only
the locker's link holds, after its `#`, and sends it to `https://factori.al/api/locker`. Caddy passes
the request to [`encrypted_study_locker.py`](encrypted_study_locker.py), the locker server, which keeps
one file of encrypted bytes for each locker in `/var/lib/factorial-study-locker`, and hands it back.
The locker server never holds the key, so neither it, nor anyone who reads its folder, can read a
study. It listens on `127.0.0.1:8791`, runs as an account systemd makes for it at each start, which
can write only to that folder ([`factorial-study-locker.service`](factorial-study-locker.service)),
and needs no settings.

What it takes, and for how long it keeps it:

- An encrypted study of 4, 16 or 64 KiB once padded, and nothing else: an image or a file does not fit.
- One file for each locker, which each change replaces: no history, and no list of lockers.
- A locker nobody changes for 30 days is removed.
- At most 256 MiB in all: past that, a new locker is refused until old ones expire.
- From one network (a /24 of IPv4, a /48 of IPv6): 20 new lockers a day, 600 changes and 3600
  reads an hour.

A locker's name, or the token that changes it, travels in the `Authorization` header, which the
access log leaves out, with the versions a browser names (`If-Match`, `If-None-Match`). The locker server
logs the status of each request, and nothing that names a locker.

To remove one locker, from its link (whoever reports a locker gives the link, and with it the key):

```bash
sudo env STATE_DIRECTORY=/var/lib/factorial-study-locker factorial-study-locker forget 'https://factori.al/#locker=...'
```

To stop every locker at once, `sudo systemctl stop factorial-study-locker`: the app then says the locker
cannot be reached, and each browser keeps its own copy of every study it was sharing.

Check that Caddy reaches the locker server:

```bash
curl -s -H 'Authorization: Locker AAAAAAAAAAAAAAAAAAAAAA' https://factori.al/api/locker
```

It prints the locker server's refusal, `{"ok": false, "error": "there is no such locker: ..."}`; an empty
answer with status `502` means the locker server is not running, and `sudo journalctl -u factorial-study-locker`
says why.

## Second opinion

A reader's own report is reviewed by a language model that calls the app's tools. The tools run in the
reader's browser (`web/second-opinion/`). The model's key cannot, so the page asks
`https://factori.al/api/review`, and Caddy passes each request to [`review_relay.py`](review_relay.py), the
review relay. It mails the reader a six-digit code to confirm the address. It sends the report's text to the
model, under the instructions the site's build wrote (`review/reviewer.json`). It hands each tool call the
model asks for to the browser, and gives the model what the call returned. A review is done when the
browser's checker passes it. The relay listens on `127.0.0.1:8792`, as an account systemd makes for it at
each start, which can write only to `/var/lib/factorial-review`
([`factorial-review.service`](factorial-review.service)).

An answer of the model can take minutes. While the page waits for one, it asks the relay every two seconds
what the model is writing (`/api/review/progress`), and its status line says so: the tool whose input is
being written, the part of the review that is reached, and the characters written so far. The relay answers
in fixed words and counts, never a word the model wrote, and does not log these answers; Caddy's log keeps a
line for each. A page whose relay has no such step counts the time and says no more, so the page and the
relay can be deployed in either order. This line says whether the relay that runs has the step:

```bash
curl -s -X POST -H 'Origin: https://factori.al' -H 'Content-Type: application/json' -d '{"session": "none"}' https://factori.al/api/review/progress
```

It prints `"error": "no review is running under that name: ..."` when it has, and `"error": "only /api/review
and its code, start, turn and stop are answered here"` when it is the relay from before: the steps under "A
change to the relay", above, then install the new one.

**The relay's settings decide who can send a report.** The page asks the relay whether it takes reports, and
opens its form when the answer says so:

- With `REVIEW_DAILY_DOLLARS=0`, or with no relay running, the form stands under "Not open yet".
- With a budget and `REVIEW_ONLY` set, the relay takes reports from the addresses it lists, 20 a day each,
  and the form opens only at `https://factori.al/second-opinion/?trial`. Every other reader sees "Not open yet".
- With a budget and `REVIEW_ONLY` empty, the form is open to everyone, one review a day for an address.
  A review that ended with no review that passed is given back to its address: always, and its code with it,
  when the model never answered or the relay was stopped, and twice a day otherwise
  (`GIVEN_BACK_PER_MAILBOX`). An address gets three codes a day, so it starts three reviews a day at most
  that the model answers.
- An address in `REVIEW_TRUSTED` has 20 reviews and 20 codes a day while the form is open to everyone: for a
  reader you want more reports from. The day's budget holds for it too, and so does the limit of six codes an
  hour for one network. During a trial, an address that `REVIEW_ONLY` does not list is still refused.

So set `REVIEW_ONLY` before the budget, try the page, and empty `REVIEW_ONLY` to open it.

What it takes, and where it stops:

- The text of a report, at most 200,000 characters. The browser takes it out of the file (Word, PDF, Excel
  or plain text, at most 10 MB) and shows it to the reader first. The file itself stays in the browser, and
  so do its pictures: a scanned report has no text to send, and the page says so.
- To one mailbox: one review and three codes a day. A code is good for 10 minutes and five tries. An address
  that has had its review is told so when it asks for a code, and is mailed none. So anyone who asks learns
  whether an address had its review that day; the ask counts for its network, six an hour at most.
- To one network (a /24 of IPv4, a /48 of IPv6): six codes an hour. In all, 300 emails a day.
- A review stops after 40 answers of the model, 80 tool calls, or two dollars. Eight reviews run at once.
- All reviews of a day (UTC) stop at `REVIEW_DAILY_DOLLARS`. A running review holds back what it may still
  cost, so the day's last reviews cannot overrun it together.

The instructions and the list of tools come from the build, never from a request, so the relay cannot be
used as a model with someone else's prompt. The browser runs the tools, so a reader who changes the page
can give the model false results: they mislead a review of their own report, and nothing else.

What it keeps, in `/var/lib/factorial-review`:

- `day.json`: today's dollars and emails, and how many codes and reviews each mailbox had today. A mailbox
  is held as a hash keyed by `key`, a secret made once, so the file holds no address.
- `reviews.jsonl`: a line for each tool call (the tool, how the call ended, its time and sizes) and a line
  for each review (its turns, tokens, cost, how it ended, and its findings, claims and checks counted by
  the fixed words of a review). No address, no network, no time of day, and no word or number of a report.
  The page shows its counts to everyone: the reviews, their cost in dollars, the median time of a call and
  the numbers of the reports that the tools computed again as numbers, the calls of each tool and the calls by how they ended as two Pareto charts, and the calls' times
  as a histogram of ten bins, with the first day counted. The relay counts the file once a day, takes the reviews that ended before today
  (UTC), and gives no counts until there are 5 of them. One number more (`week`) is given from the first
  review on, as it tells nothing of any review: how many reviews passed their check in the seven days before
  today. The page says it in a line over the form.
- `updates.jsonl`: the address of each reader who ticked "Keep me up to date", which is not ticked until
  they tick it, with the day, once for each address. The code proved the address first. It is the one file
  that holds an address, and it holds nothing of a report: it is for you to tell those readers when Second
  opinion changes ([The list of updates](#the-list-of-updates)).

Each day a backup copies `reviews.jsonl` and `updates.jsonl` off the server, and keeps each older copy 30 days, so
an address taken off the list leaves the backup 30 days later ([The backup](#the-backup)).

A report's text and the conversation about it are held in memory while the review runs, and dropped when it
ends or after 30 minutes with no word from the browser: nothing of them stays. The model's provider receives
both.

An answer of the relay can be lost on its way to the browser: a phone changes network or sleeps, or a proxy
before the relay stops waiting for the model. The page then gives the same turn again, and the relay answers
it as it did before: the model is asked once, and each call is counted once. For that the relay holds, for 30
minutes after a review ends, how it ended, in fixed words. So that only a turn waits for the model, `start`
asks it nothing: the page's first turn, which holds no result, does. `start` is answered again as it was,
with the same code, until that first turn; with another report, the second takes the first's place. A page
that is loaded again gives its last turn again, and so carries on: its tab keeps that turn, the report's text
and the calls so far until the review ends.

The model gives each calculation a reason (`why`, the first field of its `call` tool): one sentence for the
reader, which the page shows in the calculation's row. It goes to the page with the call and is kept nowhere:
the journal holds the size of a call's input, and no word of it.

A review that the checker refuses is not written again whole. The model has a fourth tool, `revise`, which
takes only the parts of the review that change, each by its name. The relay puts them into the review that was
last checked and gives the page that whole review to check, so the page knows one way to check a review, and
an older page works with this relay. The journal writes such a step as `revise`, with the size of what the
model wrote: the `tool_call` table then shows how often a review is corrected, and at what size.

A connection can also end with no sign of it, as on a tablet that comes back from another app: the relay's
answer is ready, and the page waits for it until its time limit of 330 seconds. So `progress`, which the page
asks every 2 seconds while it waits, also says which turn has its answer (`answered`: the ids of that turn's
results). A page that hears this twice for the turn it waits on gives the request up and gives the turn again,
which is answered at once as above. An older relay says no `answered`, and its page waits as before. A
question that reaches the relay just after the review ended is answered `ended`, and is no refusal: the page
asks while the turn that ends its review is answered. A slow link can take longer to carry a long answer than
the relay takes to say it is ready, so the page gives one turn's request up three times at most, and then
waits for the answer.

The reader can stop a review ("Stop", beside the time waited): the page gives `stop` the status 499.
The relay then leaves the answer the model is writing, within 5 seconds, so nothing more is generated: the
turn that waited for it is refused with HTTP 409. A `stop` that waited those 5 seconds is refused in the same
way, and the review ends all the same when its answer is left. The answer that was left counts as a turn: the
tokens it read, as the model reported them, and the tokens it wrote, which the model's provider reports only
at an answer's end, as one for each 3 characters written, which is on the high side. So a day's budget is not
passed unseen, and a review that was stopped while the model answered is given back twice a day at most, as
any other, and not always, as one the model never answered. The review ends as `quit`, and its place among
the eight is free at once. An older relay ends such a review as `broke`, with the status 499. A `stop` that
reaches the relay after the review ended is told how it ended: the page draws a review that passed as its
reader stopped it.

One answer of the model gives `check` or `revise` twice at most: each reaches the page as the whole review,
so more of them are refused, and the model is told so.

The page and the relay do not arrive together: a merge sends the page, and `setup.sh` the relay. A change to
both goes to the relay first. An older page works with this relay, as its first turn holds no result either;
this page gives `start` 60 seconds, which an older relay, that asked the model in `start`, can exceed.

A review ends with no review in one of these ways, and the journal's line says which:

- `stopped`, `cut`, `refused`: the model stopped, its answer was cut off, or it declined the document.
- `turns`, `calls`, `dollars`: the review reached a limit.
- `broke`: the page got no answer that it could go on with, and said so. The line holds `status`, the HTTP
  status the page was last given (0 for none).
- `quit`: the reader stopped the review. The line holds `status` 499.
- `abandoned`: the browser never came back. The review is ended the next time the page asks whether reports
  are taken, 30 minutes after its last word.
- `restarted`: the relay was stopped while the review ran. `systemctl restart factorial-review`, and so
  `setup.sh`, ends each running review this way, so restart the relay when no review runs if you can.

Each of them is given back to its address within the limits above, and the line says so (`given_back`).
A page that comes back to a review the relay has ended is told how it ended, for 30 minutes. After a
restart the relay knows none of the reviews it ended, so the page of one says that it stopped, and not
that the address has it back.

**To hear of each review**, set `REVIEW_ALERT_EMAIL` to your address in
`/etc/factorial/review.env` and restart the relay. It then mails that address the journal's line of each
review that ended, passed or not: the review's name, how it ended, its turns, its calls, its cost,
and whether its address has the review back. The subject says which review of the
day it is and how it ended, and the email says what the day has cost of its budget: a day with more reviews
than you expect shows in your inbox as it happens, and emptying `REVIEW_DAILY_DOLLARS` or filling `REVIEW_ONLY`
stops it. The email
holds nothing of the report and no address of the reader: the relay keeps an address only when its reader
asks for updates, so you cannot write to a reader whose review failed. The page tells that reader so, and
that the report can be sent again. The emails count in the relay's emails of the day.

**Setting it up**, once, on the server, after [Feedback](#feedback): the relay sends its codes through the
same mail server, and reads `/etc/factorial/feedback.env` and `/etc/factorial/smtp-password` for it.
`setup.sh` installed the model's SDK in `/opt/factorial-review`, and made the relay's two files where only
root can read them. Make the model's key in a workspace of its own, with a spending limit set at the
provider: the relay's budget is the first limit, and the provider's holds if the relay is wrong.

```bash
sudo nano /etc/factorial/model-key     # the key, alone; an editor keeps it out of the shell's history
sudo nano /etc/factorial/review.env    # REVIEW_ONLY=you@example.com, REVIEW_DAILY_DOLLARS=5, REVIEW_ALERT_EMAIL=you@example.com
                                       # and, once it is open: REVIEW_TRUSTED=first@example.com,second@example.com
sudo systemctl enable --now factorial-review
curl -s https://factori.al/api/review
```

The last line prints `{"ok": true, "open": true, "set_up": true, "trial": true, ...}`. `set_up` says the
relay has a budget, and `trial` that `REVIEW_ONLY` lists addresses. `counts` is `null` until 5 reviews ended
before today; from then on it holds what the page draws. With `"open": false` the relay runs and
takes no report right now: the day's budget is spent, eight reviews are running, or the site's build has no
`review/reviewer.json` yet, which the next deploy writes. The page then says "No room right now". An empty
answer with status `502` means the relay is not running, and `sudo journalctl -u factorial-review` says why.

Then send a report of your own at `https://factori.al/second-opinion/?trial`, from an address in `REVIEW_ONLY`. To
open Second opinion to everyone, empty `REVIEW_ONLY` and `sudo systemctl restart factorial-review`.

**Before the server**, a review can be made on any computer that has a checkout and a key of the model's
provider, with no browser, no email and no relay running. The script joins the relay and the page's Python in
one process, so the review asks the model what the site asks it and stops at the same limits. It prints what
each review cost, how it ended, each tool's calls, time and outcomes, and why the checker refused a review:
each refusal costs the whole review again, so they are the first thing to bring down.

```bash
uv run python scripts/review_trial.py                # the three stored examples: at most two dollars each
uv run python scripts/review_trial.py report.pdf     # a report of your own
```

```bash
sudo cat /var/lib/factorial-review/reviews.jsonl    # what the reviews say of the tools
sudo cat /var/lib/factorial-review/day.json         # what today has cost
```

### The list of updates

A reader who ticks "Keep me up to date" on the form asks to be mailed when Second opinion changes. The relay
adds the address its code proved to `updates.jsonl`, once, with the day: write to them from your own mail,
in blind copy. Each email says how to stop them: a reply that says so. Take that address off the list:

```bash
sudo cat /var/lib/factorial-review/updates.jsonl                        # each address, and the day it was added
sudo sed -i '/reader@example.com/d' /var/lib/factorial-review/updates.jsonl  # take one off: sed keeps its owner
```

The backup keeps the copies from before for 30 days, as the form says under the box.

Until 12 December 2026 the relay kept the report of each reader who let it, in `cases/`. It no longer reads or
writes that folder. To delete what is left of it:

```bash
sudo rm -r /var/lib/factorial-review/cases
```

### The journal in Postgres

To ask the journal questions in SQL, and to keep its lines whatever becomes of the file, a daily job copies it
into Postgres ([`review_postgres.py`](review_postgres.py)). Postgres runs in a container of its own
([`review-postgres.compose.yml`](review-postgres.compose.yml)) that has no network at all: no port, and no
container beside it. The one way in is `docker exec` on the server. The job is a program of its own, run by cron
as root, so the relay, which answers the network, holds no password of a database and cannot reach one.

`setup.sh` installs the job and the container's file, and starts nothing. Start the container once, then run the
job by hand to see it work:

```bash
sudo docker compose -f /etc/factorial/review-postgres.compose.yml up -d
sudo factorial-review-postgres
```

The second line answers `Postgres holds 12 reviews and 96 tool calls.`, with your own counts. Cron runs it each
day from then on. It adds the lines Postgres does not have yet, so it can run any number of times, and while the
container does not run it does nothing.

Two tables hold what the journal holds and no more: `review`, a row for each review, with its whole line as
JSON, and `tool_call`, a row for each call. No address, no network, and no word or number of a report. Five
views answer the first questions:

```bash
sudo docker exec -it factorial-review-postgres psql -U postgres review
```

```sql
SELECT * FROM review_days;        -- each day: its reviews, the percent that passed, their cost, the model's time
SELECT * FROM review_endings;     -- how the reviews ended, and the dollars, turns and calls of each ending
SELECT * FROM review_checks;      -- how often a review passes its check, and how little a correction writes
SELECT * FROM tool_statistics;    -- each tool: its calls, the percent that ended well, its median time
SELECT * FROM tool_order;         -- which tool follows which within a review, the most frequent first
```

`review_days` is the one to read each morning: a day whose `percent_passed` falls, or whose
`dollars_a_passed_review` rises, is a day to open `review_endings` for. A view is made again at each run of the
job, so a change to one reaches the server with `setup.sh` and the next run.

The page's numbers and charts are still counted by the relay, from the file. For the same tables in another
Postgres, `sudo factorial-review-postgres --print` writes the SQL, to pipe to that Postgres's `psql`. The
container keeps its data in the Docker volume `factorial-review-postgres`. Nothing backs that volume up: while
the journal file is there, one run of the job fills an empty database again, and [the backup](#the-backup) keeps the
journal file.

To close Second opinion, set `REVIEW_DAILY_DOLLARS=0` and `sudo systemctl restart factorial-review`; a review
that is running is dropped. The model and its prices are `MODEL` and `PRICE` in the relay. The SDK's version
is `review_sdk` in `setup.sh`, and the tests run at the same one (`pyproject.toml`). A change to any of them
reaches the server when `setup.sh` runs again ([Feedback](#feedback) has the commands).

### The backup

`/etc/cron.daily/factorial-review-backup` copies `reviews.jsonl` and `updates.jsonl` to a folder of an S3 bucket,
once a day. It does nothing until `/etc/factorial/review-backup.env`, which `setup.sh` makes empty and for root
alone, holds four lines (the folder, its region, and the key of a user that may only write there):

```bash
REVIEW_BACKUP=s3://<bucket>/<folder>
AWS_DEFAULT_REGION=<region>
AWS_ACCESS_KEY_ID=<the key's id>
AWS_SECRET_ACCESS_KEY=<the key's secret>
```

The bucket does the rest, and factori.al's pages promise it:

- **Versioning on, and a lifecycle rule on the folder** that deletes a noncurrent version 30 days after it became
  noncurrent. Each day's copy then replaces the day before, which the bucket keeps 30 days: an address taken off
  `updates.jsonl` leaves the backup 30 days later.
- **The key's user may only `s3:PutObject` in the folder.** It cannot read a copy or delete one, so a key taken
  from the server reaches nothing that is already there.

The job runs `aws`; Ubuntu's snap of it is `sudo snap install aws-cli --classic`. Run it once by hand, then look
for the two files in the bucket. Its only output is an error, which cron mails:

```bash
sudo /etc/cron.daily/factorial-review-backup && echo copied
```

To put a file back, download it from the bucket with a key that may read it, then:

```bash
sudo systemctl stop factorial-review
sudo cp reviews.jsonl /var/lib/factorial-review/reviews.jsonl
```

```bash
sudo chown --reference=/var/lib/factorial-review/ /var/lib/factorial-review/reviews.jsonl  # the relay's own user
sudo systemctl start factorial-review
```

The Postgres of the journal needs no backup of its own: one run of `factorial-review-postgres` fills an empty
database again from the journal.

## Retiring the old app

The old app ran from `/home/deploy/factorial` under Docker Compose, with nightly backups to
Hetzner Object Storage. Once factori.al serves Factorial:

```bash
cd /home/deploy/factorial && docker compose down    # add -v to delete the database volume too
sudo rm /etc/cron.d/doe-backup /etc/default/doe-backup /etc/logrotate.d/doe-backup
sudo rm /etc/sudoers.d/doe-caddy-reload /etc/caddy/active_backend.caddy
sudo rm -r /var/lib/factorial /home/deploy/.aws
```

`/etc/default/doe-backup` and `~/.aws` hold the bucket's credentials: revoke that access key
in the Hetzner console too. The bucket's Object Lock keeps the backups already taken until
their retention ends; the bucket can be deleted after that.

## On the server

```bash
readlink /srv/factorial/current          # the live build
cat /srv/factorial/history               # every switch, and every rollback
sudo -u factorial env SSH_ORIGINAL_COMMAND=rollback factorial-deploy /srv/factorial
```

The last line rolls back without GitHub, as the workflow would.

## The files

| File | Installed as | What it is |
|---|---|---|
| [`factorial_deploy.py`](factorial_deploy.py) | `/usr/local/bin/factorial-deploy` | The deploy key's one command |
| [`usage.py`](usage.py) | `/usr/local/bin/factorial-usage` | The usage report |
| [`usage-daily.sh`](usage-daily.sh) | `/etc/cron.daily/factorial-usage` | Keeps each finished day's counts |
| [`usage-hourly.sh`](usage-hourly.sh) | `/etc/cron.hourly/factorial-usage-public` | Writes the public `usage.json` the footer draws |
| [`sshd.conf`](sshd.conf) | `/etc/ssh/sshd_config.d/factorial.conf` | What sshd allows the deploy account |
| [`factorial.caddy`](factorial.caddy) | `/etc/caddy/factorial.caddy` | The site, its headers and its log |
| [`feedback_relay.py`](feedback_relay.py) | `/usr/local/bin/factorial-feedback` | The relay that emails a reader's report |
| [`factorial-feedback.service`](factorial-feedback.service) | `/etc/systemd/system/factorial-feedback.service` | Runs the relay |
| [`feedback.env.example`](feedback.env.example) | `/etc/factorial/feedback.env`, if missing | The relay's settings |
| [`encrypted_study_locker.py`](encrypted_study_locker.py) | `/usr/local/bin/factorial-study-locker` | The server that keeps each locker's encrypted study |
| [`factorial-study-locker.service`](factorial-study-locker.service) | `/etc/systemd/system/factorial-study-locker.service` | Runs the locker |
| [`review_relay.py`](review_relay.py) | `/usr/local/bin/factorial-review` | The relay between a reader's browser and the model that reviews a report |
| [`factorial-review.service`](factorial-review.service) | `/etc/systemd/system/factorial-review.service` | Runs the review relay |
| [`review.env.example`](review.env.example) | `/etc/factorial/review.env`, if missing | The review relay's settings |
| [`review_postgres.py`](review_postgres.py) | `/usr/local/bin/factorial-review-postgres` | Copies the review relay's journal into Postgres |
| [`review-postgres-daily.sh`](review-postgres-daily.sh) | `/etc/cron.daily/factorial-review-postgres` | Runs that copy each day |
| [`review-postgres.compose.yml`](review-postgres.compose.yml) | `/etc/factorial/review-postgres.compose.yml` | The Postgres container, with no network |
| [`review-backup-daily.sh`](review-backup-daily.sh) | `/etc/cron.daily/factorial-review-backup` | Copies the journal and the list of updates to the backup each day |
| [`setup.sh`](setup.sh) | (run once) | Installs each file above |

[`tests/deploy`](../../tests/deploy) tests the two commands, the feedback relay, the locker server, the review
relay, including what a leaked key, or anyone who finds their address, could send, the copy of the journal
into Postgres, in a Postgres the tests start, and the daily backup, with a stand-in for `aws`.
