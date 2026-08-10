#!/usr/bin/env bash
# Evidence recorder — capture test/bench/e2e runs with metadata.
# Usage:
#   evidence.sh record test  <id> --label <label> -- <test_cmd>
#   evidence.sh record bench <id> --label <label> --shape "<desc>" --warmup N --iters N --no-gate -- <bench_cmd>
#   evidence.sh env  # print env fingerprint
#   evidence.sh verify  # check all records for consistency
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${SCRIPT_DIR}/../state"
REPORTS_DIR="${SCRIPT_DIR}/../reports"

mkdir -p "${REPORTS_DIR}/evidence"

# fingerprint the environment
fingerprint_env() {
  local fp file="${STATE_DIR}/project.json"
  fp=$(python3 -c "
import json,hashlib
p=json.load(open('${file}'))
sig=f'{p[\"env\"][\"icpx\"]}|{p[\"env\"][\"gpu\"]}|{p[\"env\"][\"arch\"]}|{p[\"env\"][\"gpio_freq_pinned\"]}'
h=hashlib.sha256(sig.encode()).hexdigest()[:8]
print(h)
")
  echo "env-${fp}"
}

record_test() {
  local id="$1" label="$2"; shift 2
  local run_id="test-$(date +%s)"
  local env_id; env_id=$(fingerprint_env)
  echo "{\"run_id\":\"${run_id}\",\"env\":\"${env_id}\",\"kind\":\"test\",\"kernel\":\"${id}\",\"label\":\"${label}\",\"timestamp\":\"$(date -Iseconds)\",\"command\":\"$*\"}" > "${REPORTS_DIR}/evidence/${run_id}.json"
  echo -n "test: ${run_id} ${id}/${label} ... "
  if "$@"; then
    python3 -c "import json; j=json.load(open('${REPORTS_DIR}/evidence/${run_id}.json')); j['status']='pass'; json.dump(j,open('${REPORTS_DIR}/evidence/${run_id}.json','w'))"
    echo "PASS"
  else
    python3 -c "import json; j=json.load(open('${REPORTS_DIR}/evidence/${run_id}.json')); j['status']='fail'; json.dump(j,open('${REPORTS_DIR}/evidence/${run_id}.json','w'))"
    echo "FAIL"
    return 1
  fi
}

record_bench() {
  local id="$1" label="$2"; shift 2
  local run_id="bench-$(date +%s)"
  local env_id; env_id=$(fingerprint_env)
  echo "{\"run_id\":\"${run_id}\",\"env\":\"${env_id}\",\"kind\":\"bench\",\"kernel\":\"${id}\",\"label\":\"${label}\",\"timestamp\":\"$(date -Iseconds)\",\"command\":\"$*\"}" > "${REPORTS_DIR}/evidence/${run_id}.json"
  echo -n "bench: ${run_id} ${id}/${label} ... "
  local output
  if output=$("$@" 2>&1); then
    echo "${output}"
    echo "${output}" > "${REPORTS_DIR}/evidence/${run_id}.log"
    python3 -c "
import json,sys
log=open('${REPORTS_DIR}/evidence/${run_id}.log').read()
j=json.load(open('${REPORTS_DIR}/evidence/${run_id}.json'))
for line in log.strip().split('\n'):
    if line.startswith('{'):
        try:
            b=json.loads(line)
            j['median_ms']=b.get('median_ms')
            j['p90_ms']=b.get('p90_ms')
            j['stddev_ms']=b.get('stddev_ms')
            j['min_ms']=b.get('min_ms')
            j['iters']=b.get('iters')
        except: pass
j['status']='recorded'
json.dump(j,open('${REPORTS_DIR}/evidence/${run_id}.json','w'))
"
  else
    echo "FAIL: ${output}"
    python3 -c "import json; j=json.load(open('${REPORTS_DIR}/evidence/${run_id}.json')); j['status']='fail'; json.dump(j,open('${REPORTS_DIR}/evidence/${run_id}.json','w'))"
    return 1
  fi
}

case "${1:-}" in
  record)
    kind="$2"; id="$3"; shift 3
    # parse label
    label=""; args=()
    while [[ $# -gt 0 ]]; do
      case "$1" in --label) label="$2"; shift 2 ;; --shape|--warmup|--iters|--no-gate|--dtype|--shape-class) args+=("$1" "$2"); shift 2 ;; --) shift; break ;; *) break ;; esac
    done
    case "$kind" in
      test)  record_test  "$id" "$label" "$@" ;;
      bench) record_bench "$id" "$label" "$@" ;;
      *) echo "unknown kind: $kind" >&2; exit 2 ;;
    esac
    ;;
  env)
    fingerprint_env
    ;;
  *)
    echo "usage: evidence.sh {record|env} ..." >&2; exit 2
    ;;
esac