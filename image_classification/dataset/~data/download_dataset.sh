#!/usr/bin/env bash
set -euo pipefail

# The original vit.sh calls this path before launching its training workers.
data_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$data_root/../../goat"
python download_data.py --data-root "${DATA_ROOT:-$data_root}" "$@"
