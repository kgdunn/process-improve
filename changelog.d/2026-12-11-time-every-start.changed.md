- **`factorial-usage` times every start of Python on factori.al, whole.** The report timed a start only
  where the browser downloaded the app's own Python, on a first visit and after a deploy, and left out the
  time to unpack and import it. As Python starts, the app's worker now asks the site for one small file
  (`start.txt`), past every cache, at two steps: once Pyodide and its packages are loaded, and as Python is
  ready. A request names its step and holds nothing of the reader. The report times each start to the second
  request, apart for a first visit, the first visit after a deploy, and any other, and splits it in three:
  the page, Pyodide, and process-improve. A start is timed where the log holds it whole, so two that overlap
  from one network and browser are left out. Starts of a build before this change are no longer timed. Run
  `setup.sh` on the server to install the new report (#1846).
