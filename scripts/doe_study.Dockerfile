# What an agent of scripts/doe_study.py works in: Python and its packages, and nothing of this repository's truth.
#
#   docker build -t doe-study-python --target python -f scripts/doe_study.Dockerfile .
#   docker build -t doe-study-tools  --target tools  -f scripts/doe_study.Dockerfile .     (after: uv build --wheel)
FROM python:3.13-slim AS base
RUN pip install --no-cache-dir numpy pandas scipy statsmodels scikit-learn openpyxl

FROM base AS python
RUN pip install --no-cache-dir pyDOE3

FROM base AS tools
COPY dist/*.whl /tmp/
# The benchmark's true processes are in the package: they are taken out of the copy the agent can read.
RUN pip install --no-cache-dir "$(ls /tmp/*.whl)[all]" && rm /tmp/*.whl \
 && rm "$(python -c 'import process_improve.experiments.benchmark as b; print(b.__file__)')" \
 && find / -name 'benchmark*.pyc' -path '*process_improve*' -delete \
 && ! python -c 'import process_improve.experiments.benchmark' 2>/dev/null
COPY skills/doe-designer /skill
