#!/bin/zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SITE_PACKAGES_DIR="${1:-$ROOT_DIR/.venv311/lib/python3.11/site-packages}"

if [[ ! -d "$SITE_PACKAGES_DIR" ]]; then
  echo "site-packages directory not found: $SITE_PACKAGES_DIR" >&2
  exit 1
fi

echo "Clearing macOS quarantine attributes under:"
echo "  $SITE_PACKAGES_DIR"

xattr -dr com.apple.quarantine "$SITE_PACKAGES_DIR"

echo "Done."
