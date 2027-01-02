.. _ai_assistants:

Use the tools from an AI assistant
==================================

An assistant that speaks the `Model Context Protocol <https://modelcontextprotocol.io/>`_ (MCP)
can design an experiment, write its run sheet and analyze its results by calling this package. The
assistant holds the conversation; the package does every computation, so each number in the answer
can be reproduced. This matters most for the design itself: a language model asked to write out a
fractional factorial often returns one of a lower resolution than it claims, and with the tools it
has no need to write one.

The assistant gets more than 60 tools from one registry (:doc:`/api/tooling`): designs and their
analysis, multivariate models, control charts, robust statistics and the simulators. A tool takes
its data in the call and returns its result in the answer. No tool takes a file path or an address,
so the assistant cannot ask the server to read or to fetch anything the caller did not send.

.. code-block:: bash

   pip install 'process-improve[mcp]'

Two ways to run the server
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Transport
     - When
     - Command
   * - stdio
     - The assistant runs on your machine and starts the server itself: Claude Desktop, Claude
       Code, GitHub Copilot in VS Code, Cursor.
     - ``process-improve-mcp``
   * - Streamable HTTP
     - The assistant runs somewhere else and reaches the server at an address: Microsoft Copilot
       Studio, Microsoft 365 Copilot, a company's own agent.
     - ``process-improve-mcp --transport streamable-http``

An assistant on your machine
----------------------------

**GitHub Copilot in VS Code.** Put this in ``.mcp.json`` at the root of the workspace, or run
**MCP: Add Server** from the Command Palette:

.. code-block:: json

   {
     "mcpServers": {
       "process-improve": {
         "type": "stdio",
         "command": "process-improve-mcp",
         "tools": ["*"]
       }
     }
   }

**Claude Desktop.** Add the server to ``claude_desktop_config.json``:

.. code-block:: json

   {
     "mcpServers": {
       "process-improve": {"command": "process-improve-mcp"}
     }
   }

**Claude Code.**

.. code-block:: bash

   claude mcp add process-improve -- process-improve-mcp

For Claude, the ``doe-designer`` skill in the repository's ``skills/`` folder adds the method on top
of the tools: which design to reach for, and what to do with the answer.

Carry the plan on in the browser
--------------------------------

The person who plans a study with an assistant is often not the person who runs it, and may have no
Python. The tool ``open_in_factorial`` ends the planning with a link: it opens the study's brief in
`Factorial <https://factori.al/>`_, the package's browser app, where a person makes the design, types
in the results and reads the analysis with nothing to install.

- The link carries the brief only: the factors, the responses, the limits on the settings and the
  aim. It carries no design. The app puts the brief in its form, the person checks each line, and the
  app makes the design in their browser.
- The brief is packed after the ``#`` of the link, which a browser sends to no server. Nothing is
  stored anywhere, and there is no account.
- The tool refuses a brief the app's form cannot hold, such as a factor's name with a space in it, and
  says what to change.

Ask for it in words, "give me a link that opens this study in Factorial", or call it from Python:

.. code-block:: python

   from process_improve.experiments.app_link import brief_link

   link = brief_link(
       factors=[
           {"name": "Temperature", "low": 120, "high": 150, "units": "degC"},
           {"name": "Pressure", "low": 1, "high": 5, "units": "bar"},
           {"name": "Catalyst", "type": "categorical", "levels": ["A", "B"]},
       ],
       responses=[{"name": "Yield", "units": "%", "goal": "maximize"}],
       constraints=["Temperature + 10*Pressure <= 190"],
       aim="interactions",
   )
   print(link)  # https://factori.al/#b=...

Have an assistant review a report
---------------------------------

``process_improve.review`` is a second opinion on a document about a designed experiment: a plan, a
set of results or a finished analysis. An assistant reads the document and judges it; the tools
compute, and each call is recorded. The review has a fixed structure. A checker refuses one with a
computed number that no tool call gave. It also compares each number that the assistant copied from the
document with the tool's, and refuses one called reproduced that is not. The page drawn from it ends with the Python code that
reproduces it and a link that opens its runs in `Factorial <https://factori.al/>`_.

The instructions for the assistant ship with the library, so they match the version installed. No
MCP server is needed: the assistant runs commands.

.. code-block:: bash

   pip install process-improve
   python -m process_improve.review instructions   # how to make a review: the assistant reads this
   python -m process_improve.review                # every command

Ask the assistant to run the first command and to follow what it prints for your document. In Claude
Code the ``doe-reviewer`` skill does that for you:

.. code-block:: text

   /plugin marketplace add kgdunn/process-improve
   /plugin install doe-reviewer@process-improve

This route is tested with Claude Code. Other assistants that can run a command can follow the same
instructions; they are not tested.

Review a table of runs with no assistant
----------------------------------------

A table of runs needs no assistant. Fixed rules ask the tools the same questions of every table and
write the review from the answers: whether the runs are balanced, what is aliased, whether the order
of the runs follows a factor, whether the model fits, and which run is out of line. Nothing reads
prose, so the checks that need a reader (is the design the one the document states, does each
conclusion follow) are marked as not checked.

.. code-block:: bash

   python -m process_improve.review rules table.json review.json trace.jsonl [report.md]
   python -m process_improve.review page review.json trace.jsonl report.html

``table.json`` says what each column is: a ``factor``, a ``response``, the ``block``, the run ``order``, or
``ignore``. A column of the run ``order`` holds each run's place in the order the runs were made; without one,
``in_run_order`` says that the rows are in that order.

.. code-block:: json

   {
     "title": "Seal strength",
     "columns": [
       {"name": "Temperature", "role": "factor", "units": "°C"},
       {"name": "Day", "role": "block"},
       {"name": "Strength", "role": "response"}
     ],
     "rows": [[140, 1, 16.3], [160, 1, 19.6], [140, 2, 16.5], [160, 2, 19.4]],
     "in_run_order": true
   }

With a report as the fourth argument, each number that the rules can read in its tables of effects is compared
with what the tools give, and a table that lists some terms of the model with a fit of those terms. The
review counts three kinds of number apart: those that are the fit's; those that are the fit's by one reading of their
whole column, such as effects under the heading "Coefficient", which it names, and leaves to you when the column's own
heading does not say so; and those that are wrong, because they are out of line with their column or their row. A
caption or footnote that says how a statistic was made, such as "p-values adjusted by ...", only keeps its column from
being judged; no words of the report confirm a number. `Second opinion <https://factori.al/second-opinion/>`_ runs the same rules in your browser, on a
table you paste.

An assistant somewhere else
---------------------------

.. code-block:: bash

   export PROCESS_IMPROVE_MCP_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
   process-improve-mcp --transport streamable-http --host 0.0.0.0 --port 8000

The tools are then at ``http://<host>:8000/mcp``. Each request stands alone and is answered in one
JSON body, so the server can run as several copies behind a load balancer.

What this transport turns on:

- **Safe mode.** Every call is validated against the tool's input model, then run in a process of
  its own with a time limit (10 s unless set otherwise) and a memory limit (1024 MB). The limits are
  settings of :mod:`process_improve.config`.
- **A key.** On any address but ``127.0.0.1``, a caller sends the key in an ``X-API-Key`` header, or
  as ``Authorization: Bearer <key>``, and is answered ``401`` without it. The server does not start
  on such an address without ``PROCESS_IMPROVE_MCP_API_KEY``.

What it leaves to what stands in front of it:

- **TLS.** The server speaks plain HTTP. Put it behind the HTTPS endpoint of your container
  platform or gateway.
- **Who the caller is.** One key is one identity. A gateway gives each user their own, and limits
  how often each may call.

Microsoft Copilot Studio
~~~~~~~~~~~~~~~~~~~~~~~~

Copilot Studio reaches the server from Microsoft's cloud, so the server needs an address that
cloud can reach, over HTTPS. Then, in the agent:

1. Turn on generative orchestration: Copilot Studio requires it for MCP.
2. Open **Tools**, select **Add a tool**, then **New tool**, then **Model Context Protocol**.
3. Give the **Server name**, the **Server description** and the **Server URL** (the address that
   ends in ``/mcp``).
4. For the authentication choose **API key**, of type **Header**, and name the header
   ``X-API-Key``.
5. Select **Create**, then **Create a new connection** and give the key, then **Add to agent**.

These steps follow `Microsoft's documentation
<https://learn.microsoft.com/microsoft-copilot-studio/mcp-add-existing-server-to-agent>`_ as it
read on 30 November 2026. They were not run against a Copilot Studio tenant when this page was
written.

Known limits there, from `Microsoft's troubleshooting page
<https://learn.microsoft.com/microsoft-copilot-studio/mcp-troubleshooting>`_:

- A tool whose input uses a reference type is left out. No tool of this package uses one: each
  tool's input is written out in full.
- An input that offers a fixed set of choices is shown to the agent as free text. The library still
  refuses a value outside the set, and says which values it takes.
- A company's data policy for Power Platform connectors applies to an MCP server too.

Any other client
~~~~~~~~~~~~~~~~

Give the client the address and the header. For Claude Code:

.. code-block:: bash

   claude mcp add --transport http process-improve https://<host>/mcp --header "X-API-Key: <key>"

On your own machine, ``process-improve-mcp --transport streamable-http`` with no ``--host`` serves
``http://127.0.0.1:8000/mcp`` to that machine alone, and asks for no key.
