# Allowlisted commands run here. The checkout is mounted at /work at run time;
# this image does not contain the repository.
#
#   docker build -t agentic-ci-sandbox:local sandbox
FROM python:3.12-slim

RUN pip install --no-cache-dir ruff pytest \
    && useradd --system --create-home --shell /usr/sbin/nologin sandbox

USER sandbox
WORKDIR /work

ENV PYTHONDONTWRITEBYTECODE=1 \
    RUFF_CACHE_DIR=/tmp/ruff \
    XDG_CACHE_HOME=/tmp
