#!/usr/bin/env bash
# Remote runner — execute commands on the Intel GPU host via SSH.
# Usage:
#   run.sh exec "<command>"
#   run.sh profile "<command>"
#   run.sh upload <local> <remote>
#   run.sh download <remote> <local>
set -euo pipefail

CONFIG="${CONFIG:-.sycl/config.json}"
HOST=$(python3 -c "import json; print(json.load(open('${CONFIG}'))['target']['remote']['host'])")
PORT=$(python3 -c "import json; print(json.load(open('${CONFIG}'))['target']['remote']['port'])")
USER=$(python3 -c "import json; print(json.load(open('${CONFIG}'))['target']['remote']['user'])")
IDENTITY=$(python3 -c "import json; print(json.load(open('${CONFIG}'))['target']['remote']['identity_file'])")
REMOTE_BASE="/root/workspace/deepmd-kit"

SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10 -p ${PORT} -i ${IDENTITY}"

case "${1:-}" in
  exec)
    shift
    ssh ${SSH_OPTS} "${USER}@${HOST}" "mkdir -p ${REMOTE_BASE} && cd ${REMOTE_BASE} && bash -l -c '$*'"
    ;;
  profile)
    shift
    ssh ${SSH_OPTS} "${USER}@${HOST}" "mkdir -p ${REMOTE_BASE} && cd ${REMOTE_BASE} && bash -l -c '$*'"
    ;;
  upload)
    local_file="$2"; remote_path="$3"
    remote_dir=$(dirname "${remote_path}")
    ssh ${SSH_OPTS} "${USER}@${HOST}" "mkdir -p ${REMOTE_BASE}/${remote_dir}"
    scp ${SSH_OPTS} "${local_file}" "${USER}@${HOST}:${REMOTE_BASE}/${remote_path}"
    ;;
  download)
    remote_path="$2"; local_file="$3"
    scp ${SSH_OPTS} "${USER}@${HOST}:${REMOTE_BASE}/${remote_path}" "${local_file}"
    ;;
  env)
    shift
    ssh ${SSH_OPTS} "${USER}@${HOST}" "icpx --version 2>&1; echo ---; sycl-ls --verbose 2>&1 || sycl-ls 2>&1"
    ;;
  *)
    echo "usage: run.sh {exec|profile|upload|download|env} ..." >&2; exit 2
    ;;
esac