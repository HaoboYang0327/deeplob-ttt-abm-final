#!/usr/bin/env bash
# Install the pinned official aarch64 uv binary used by roihu/runtime.sh.
set -euo pipefail

readonly UV_VERSION=0.11.6
readonly UV_ARCHIVE=uv-aarch64-unknown-linux-gnu.tar.gz
readonly UV_ARCHIVE_SHA256=d5be4bf7015ea000378cb3c3aba53ba81a8673458ace9c7fa25a0be005b74802
readonly UV_BINARY_SHA256=e3424d632331fce085f3f54c4192e8fbae8edc91f4393e6783ebc68bac11ef28

if [[ "$(uname -m)" != aarch64 ]]; then
  echo "ERROR: This installer is for Roihu aarch64 hosts." >&2
  exit 1
fi

PROJECT_ROOT=${PROJECT_ROOT:-/scratch/project_2022841/deeplob_ttt}
if [[ ! -d "${PROJECT_ROOT}" ]]; then
  echo "ERROR: Missing project root: ${PROJECT_ROOT}" >&2
  exit 1
fi
PROJECT_ROOT=$(realpath "${PROJECT_ROOT}")
tools_dir=${PROJECT_ROOT}/tools
install_dir=${tools_dir}/uv-${UV_VERSION}
if [[ -L "${tools_dir}" || -L "${install_dir}" ]]; then
  echo "ERROR: Refusing to install through a tools-directory symlink." >&2
  exit 1
fi
mkdir -p "${install_dir}"

if [[ -x "${install_dir}/uv" && ! -L "${install_dir}/uv" ]] && \
   [[ "$(sha256sum "${install_dir}/uv" | cut -d ' ' -f 1)" == "${UV_BINARY_SHA256}" ]]; then
  "${install_dir}/uv" --version
  exit 0
fi

staging_dir=$(mktemp -d "${tools_dir}/.uv-install.XXXXXXXX")
trap 'rm -rf -- "${staging_dir}"' EXIT
curl --fail --location --retry 3 --connect-timeout 20 --max-time 180 \
  --output "${staging_dir}/${UV_ARCHIVE}" \
  "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/${UV_ARCHIVE}"
(
  cd "${staging_dir}"
  printf '%s  %s\n' "${UV_ARCHIVE_SHA256}" "${UV_ARCHIVE}" | sha256sum --check --status
)
tar --extract --gzip --file "${staging_dir}/${UV_ARCHIVE}" \
  --directory "${staging_dir}" --strip-components=1 \
  --no-same-owner --no-same-permissions uv-aarch64-unknown-linux-gnu/uv
printf '%s  %s\n' "${UV_BINARY_SHA256}" "${staging_dir}/uv" | sha256sum --check --status
chmod 755 "${staging_dir}/uv"
# Move the verified file atomically; never follow an existing uv symlink.
mv --force --no-target-directory "${staging_dir}/uv" "${install_dir}/uv"
"${install_dir}/uv" --version
