# Parity environment for live eval runs: Hermes built from source at the
# same commit pstack's validate-gold gate pins (HERMES_PIN in
# iap/pstack .github/workflows/validate-gold.yml), not the older pip
# release whose session schema predates token/cost columns (usage fields
# grade as null there). Bump HERMES_REF deliberately, with a re-pin note.
FROM python:3.12-slim

ARG HERMES_REF=d8778557d325ba4ad5c7da02ec9717c7e7b72e66

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates ripgrep \
 && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/NousResearch/hermes-agent /opt/hermes-agent \
 && cd /opt/hermes-agent \
 && git checkout "$HERMES_REF"

RUN pip install --no-cache-dir uv pytest pyyaml

WORKDIR /opt/hermes-agent
RUN uv sync
# The harness runs under the venv python (PATH puts it first): give it the
# same pytest/pyyaml as the system python so `python` in the runbook works
# for seed_home (yaml) and protected-test runs (pytest) alike.
RUN uv pip install --python /opt/hermes-agent/.venv/bin/python pytest pyyaml

ENV PATH="/opt/hermes-agent/.venv/bin:${PATH}" \
    HERMES_HOME=/hermes-home \
    PSTACK_ROOT=/pstack

WORKDIR /eval
CMD ["python", "tools/evals/run.py", "--help"]
