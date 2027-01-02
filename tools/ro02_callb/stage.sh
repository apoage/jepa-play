#!/usr/bin/env bash
# Local only. No wrapper or remote access.
set -euo pipefail
cd "$(dirname "$0")/../.."
export JEPA_PLAY_MAIN=${JEPA_PLAY_MAIN:-$PWD}
exec "$JEPA_PLAY_MAIN/.venv/bin/python" -B -m tools.ro02_callb.stage --par 2 --gated 1 "$@"
