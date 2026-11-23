#!/usr/bin/env bash
# Deploy exactly HEAD; preserve remote tools/data/results and local dirty work.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
destination=/scratch/project_2022841/deeplob_ttt
revision=$(git rev-parse HEAD)
ssh -o BatchMode=yes roihu-gpu "mkdir -p ${destination}"
git archive HEAD AGENTS.md README.md THIRD_PARTY_NOTICES.md configs docs reference roihu scripts src tests data vendor pyproject.toml uv.lock .python-version \
  | ssh -o BatchMode=yes roihu-gpu "tar -xf - -C ${destination}"
printf '%s\n' "${revision}" | ssh -o BatchMode=yes roihu-gpu "cat > ${destination}/.source_commit"
echo "Synced committed source ${revision} to roihu-gpu:${destination}"
