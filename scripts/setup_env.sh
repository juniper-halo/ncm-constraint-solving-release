#!/usr/bin/env bash
# Set up the project environment with uv.
#
# Usage: scripts/setup_env.sh [--scrape] [--recreate] [--no-test]
#   --scrape     also install the UIUC scraping extras (requests, beautifulsoup4)
#   --recreate   delete .venv and build it from scratch
#   --no-test    skip the test run at the end
set -euo pipefail

PYTHON_VERSION="3.13"   # 3.15 is newer than current PyTorch wheels support
EXTRAS=()
RECREATE=0
RUN_TESTS=1

for arg in "$@"; do
  case "$arg" in
    --scrape)   EXTRAS+=(--extra scrape) ;;
    --recreate) RECREATE=1 ;;
    --no-test)  RUN_TESTS=0 ;;
    -h|--help)  sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Install it with:" >&2
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi
echo "==> $(uv --version)"

if [[ $RECREATE -eq 1 && -d .venv ]]; then
  echo "==> Removing existing .venv"
  rm -rf .venv
fi

echo "==> Pinning Python $PYTHON_VERSION"
uv python install "$PYTHON_VERSION"
uv python pin "$PYTHON_VERSION"

echo "==> Installing dependencies (incl. dev group)"
uv sync --group dev ${EXTRAS[@]+"${EXTRAS[@]}"}

echo "==> Checking torch"
uv run python - <<'PY'
import torch
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"torch {torch.__version__}, device: {device}")
PY

if [[ $RUN_TESTS -eq 1 ]]; then
  echo "==> Running tests"
  uv run pytest -q
fi

echo
echo "Done. Activate with: source .venv/bin/activate  (or prefix commands with 'uv run')"
