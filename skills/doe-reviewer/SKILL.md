---
name: doe-reviewer
description: Review a document about a designed experiment (a plan, a set of results, or a finished analysis) and return a structured report whose computed numbers all come from process-improve tool calls. Use when the user gives a report, paper, thesis chapter, slide deck or spreadsheet about a designed experiment and asks whether the design is sound, whether the analysis is right, whether the reported numbers reproduce, whether the conclusions follow, or for a second opinion before more runs are made. The report ends with the Python code that reproduces it and a link that opens the data in Factorial.
license: MIT
---

# Reviewing a document about a designed experiment

The instructions ship inside the `process-improve` library, so they always match
the version that is installed. This file only says how to get them.

1. See that the library is there, and install it when it is not:

   ```bash
   python -m process_improve.review list || pip install --upgrade process-improve
   ```

2. Print the instructions. Read all of them before you open the document, and
   follow them:

   ```bash
   python -m process_improve.review instructions
   ```

`No module named process_improve.review` means the installed library is older
than the reviewer: the upgrade in step 1 brings it.

[Three worked examples](examples/) show a document, its review and the tool
calls behind it: a plan, a set of results, and a finished analysis.
