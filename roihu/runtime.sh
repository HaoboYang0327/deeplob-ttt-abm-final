#!/usr/bin/env bash
# Source this file, then use roihu_python for every Python entry point.

roihu_prepare_runtime() {
  PROJECT_ROOT=${PROJECT_ROOT:-/scratch/project_2022841/deeplob_ttt}
  ROIHU_PYTORCH_MODULE=${ROIHU_PYTORCH_MODULE:-python-pytorch/2.10}
  ROIHU_BIND_ROOT=${ROIHU_BIND_ROOT:-/scratch/project_2022841}
  ROIHU_UV_BIN=${ROIHU_UV_BIN:-${PROJECT_ROOT}/tools/uv-0.11.6/uv}
  ROIHU_CONTAINER_PYTHON=${ROIHU_CONTAINER_PYTHON:-/usr/bin/python}
  ROIHU_USE_GPU=${ROIHU_USE_GPU:-1}

  if [[ ! -d "${PROJECT_ROOT}" || ! -d "${ROIHU_BIND_ROOT}" ]]; then
    echo "ERROR: Roihu project or bind root is missing." >&2
    return 1
  fi
  if [[ "${ROIHU_USE_GPU}" != 0 && -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: GPU Python commands require a Slurm allocation." >&2
    return 1
  fi

  # Site Lmod scripts read optional variables (including FPATH) without
  # defaults. Temporarily relax nounset while initializing/loading modules.
  local restore_nounset=0 module_status=0
  if [[ "$-" == *u* ]]; then
    restore_nounset=1
    set +u
  fi
  if ! type module >/dev/null 2>&1 || [[ -z "${MODULEPATH:-}" ]]; then
    export LMOD_MODULEPATH_INIT=/appl/modulefiles/.modulepath_init_aarch64
    if [[ -z "${MODULEPATH:-}" ]]; then
      # The profile otherwise skips MODULEPATH construction after a partial
      # initialization inherited from another noninteractive shell.
      unset MODULEPATH_ROOT
    fi
    # The full profile expands the architecture-specific module search paths;
    # init/bash alone defines the function but leaves MODULEPATH undefined.
    source /usr/share/lmod/9.1.2/init/profile || module_status=$?
  fi
  if [[ "${module_status}" == 0 && -n "${MODULEPATH:-}" ]]; then
    module load "${ROIHU_PYTORCH_MODULE}" || module_status=$?
  elif [[ "${module_status}" == 0 ]]; then
    echo "ERROR: Roihu Lmod initialization left MODULEPATH empty." >&2
    module_status=1
  fi
  if [[ "${restore_nounset}" == 1 ]]; then
    set -u
  fi
  if [[ "${module_status}" != 0 ]]; then
    return "${module_status}"
  fi
  ROIHU_IMAGE=${SIF:?The PyTorch module did not define SIF}
  if [[ ! -r "${ROIHU_IMAGE}" ]]; then
    echo "ERROR: Missing PyTorch image: ${ROIHU_IMAGE}" >&2
    return 1
  fi
  if [[ ! -x "${ROIHU_UV_BIN}" ]]; then
    echo "ERROR: Missing pinned aarch64 uv binary: ${ROIHU_UV_BIN}" >&2
    return 1
  fi

  export PROJECT_ROOT ROIHU_IMAGE ROIHU_PYTORCH_MODULE
  export PYTHONNOUSERSITE=1
  export APPTAINERENV_PYTHONNOUSERSITE=1
  export APPTAINERENV_PYTHONPATH="${PROJECT_ROOT}"
  # An absolute interpreter inside the image avoids probing the host wrapper.
  # The final experiment wrapper sets IEEE FP32 explicitly before model work.
}

roihu_python() {
  roihu_prepare_runtime || return
  local -a container_args=(exec --bind "${ROIHU_BIND_ROOT}:${ROIHU_BIND_ROOT}")
  if [[ "${ROIHU_USE_GPU}" != 0 ]]; then
    container_args+=(--nv)
  fi
  (
    cd "${PROJECT_ROOT}" || exit
    if [[ "${ROIHU_USE_GPU}" == 0 ]]; then
      # The module exports this flag; disable it for lightweight CPU checks.
      export APPTAINER_NV=false
    fi
    apptainer "${container_args[@]}" "${ROIHU_IMAGE}" \
      "${ROIHU_UV_BIN}" run --no-project --no-managed-python \
      --python "${ROIHU_CONTAINER_PYTHON}" python "$@"
  )
}
