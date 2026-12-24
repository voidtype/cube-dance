#!/bin/zsh
set -eu
cd "${0:A:h}/../.."
exec .venv/bin/python tools/prolink_lab/run.py --live "$@"
