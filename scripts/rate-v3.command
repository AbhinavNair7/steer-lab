#!/bin/zsh
set -eu
cd "$(dirname "$0")/../api"
exec .venv/bin/python -m steer_lab.reactive_v3_challenge2 rate
