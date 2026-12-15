.. _security:

For an IT or security review
============================

This page is for a reviewer in IT, security or procurement. It says what happens to your data, and
how the software is built and released, for both parts of the project: process-improve, the Python
package, and Factorial, the browser app at https://factori.al/. Each statement names the file that
shows it, in the `repository <https://github.com/kgdunn/process-improve>`_, so nothing here has to be
taken on trust. Where the answer is no, it says no.

In short
--------

- **Your data stays on your device.** Factorial does every calculation in the browser tab. A study
  leaves the device only when its user sends it, and a study shared with a colleague is encrypted
  in the browser first, with a key the server never receives.
- **One page sends a document to a language model, when its user asks.** Second opinion
  (https://factori.al/second-opinion/) reviews a report of a designed experiment. The browser takes the
  text out of the file and shows it; on "Review my report" the text goes through the site's server
  to Anthropic, which runs the model. The calculations still run in the browser. The server keeps
  no copy of the text. It keeps the user's email address only if they tick the form's box "Keep me
  up to date", which is not ticked until they tick it, to tell them when Second opinion changes; a
  backup stored in the EU keeps an address 30 days after it comes off that list. A
  table of runs given to the same page ("Your runs") is reviewed by fixed rules in the browser, and
  is sent nowhere: the site counts only that a review was made, from one request
  that holds nothing of the table. Nothing else on the site calls an AI service.
- **The page can reach four hosts and no other**, by its Content-Security-Policy: ``factori.al``,
  ``cdn.jsdelivr.net``, ``pypi.org`` and ``files.pythonhosted.org``. It sets no cookie and loads no
  tracking script.
- **There is no account.** The project wants to know as little about
  the people who use it as it can, and only as much as makes a useful tool: how often each page is
  opened, and not by whom.
- **A release is signed, and lists what is in it.** It is published only from a version tag, to
  PyPI by trusted publishing, with a sigstore attestation (PEP 740) and a CycloneDX bill of
  materials.
- **The code is scanned and tested on every change**: CodeQL on the Python and the JavaScript,
  the tests on Python 3.11 to 3.14 over three operating systems, and a coverage gate of 96%.
- **All of it is open**, under the MIT license, and the app runs from your own server if you want
  it to.

What is not offered: a support contract, a service level, a third-party penetration test, or a
certificate such as SOC 2 or ISO 27001. One person maintains the project, and only the latest
release gets security fixes.

Where each statement is shown
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Statement
     - Where to check it
   * - What Factorial does with a study: where it is computed and kept, what a server sees, and how
       a shared study is encrypted.
     - `How Factorial works <https://factori.al/technical-details-how-factorial-works.html>`_, which
       the tests hold to the code (``tests/web/page/test_about.py``).
   * - What Second opinion sends when a report is sent in, who receives it, and what the server
       writes down.
     - ``deploy/factorial/review_relay.py``, and "What does a server see?" on
       `How Factorial works <https://factori.al/technical-details-how-factorial-works.html>`_.
   * - The hosts a page may reach, and the headers every page is sent with.
     - ``deploy/factorial/factorial.caddy``
   * - How a release is built, signed and published, and its bill of materials.
     - ``.github/workflows/publish.yml``; the attestation is with each file on
       `PyPI <https://pypi.org/project/process-improve/#files>`_, and the bill of materials with
       each `GitHub release <https://github.com/kgdunn/process-improve/releases>`_.
   * - Code scanning, and updates of the dependencies.
     - ``.github/workflows/codeql.yml``, ``.github/dependabot.yml``
   * - The tests a change must pass.
     - ``.github/workflows/run-tests.yml``, ``pytest.ini``, ``.github/workflows/mutation.yml``
   * - That the statistics are right.
     - :doc:`validation`
   * - How to report a vulnerability, and which versions are fixed.
     - ``SECURITY.md``
   * - The findings so far, each with its threat model and its fix.
     - ``SECURITY_AUDIT.md``
   * - What protects the tools when an AI assistant on another machine calls them.
     - :doc:`user_guide/ai_assistants`

The questionnaire, answered
---------------------------

The questions a vendor review most often asks, each with its answer and the place to check it.
:download:`Download them as one file <_static/security-questionnaire.csv>`, to paste the answers
into your own form.

.. questionnaire:: _static/security-questionnaire.csv
