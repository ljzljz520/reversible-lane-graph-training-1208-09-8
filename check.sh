#!/usr/bin/env bash
# End-to-end delivery check for TidalNet:
#   1. build the C++ core
#   2. run the unittest suite
#   3. run the 20-item acceptance suite (incl. 400k-edge perf gate)
#   4. smoke the web/API surface on a 4-worker SO_REUSEPORT server and
#      run the HTTP load gate (>=5000 QPS, P95<100ms)
#   5. exercise the interactive control APIs on a fresh 1-worker server
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PORT_A="${TN_PORT_A:-18080}"
PORT_B="${TN_PORT_B:-18081}"
HTTP_QUERIES="${TN_HTTP_QUERIES:-5000}"
HTTP_CONC="${TN_HTTP_CONC:-32}"
HTTP_WORKERS="${TN_HTTP_WORKERS:-4}"
LOG_A="/tmp/tidalnet_check_a.log"
LOG_B="/tmp/tidalnet_check_b.log"

SRV_A_PID=""
SRV_B_PID=""

stop_server() {
  local pid="$1"
  [ -z "$pid" ] && return 0
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.25
    done
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

cleanup() {
  stop_server "$SRV_B_PID"
  stop_server "$SRV_A_PID"
}
trap cleanup EXIT INT TERM

wait_health() {
  local base="$1" log="$2" pid="$3" i
  for i in $(seq 1 90); do
    if curl -sf -m 2 "$base/api/health" 2>/dev/null | grep -q '"ok": *true'; then
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "server process exited early; log tail:" >&2
      tail -n 40 "$log" >&2 || true
      return 1
    fi
    sleep 0.5
  done
  echo "timed out waiting for $base; log tail:" >&2
  tail -n 40 "$log" >&2 || true
  return 1
}

port_free_or_die() {
  local port="$1"
  if curl -s -m 1 "http://127.0.0.1:$port/api/health" >/dev/null 2>&1; then
    echo "port $port already answers /api/health; stop the existing server or set TN_PORT_A/TN_PORT_B" >&2
    exit 2
  fi
}

echo "== [1/5] build native core =="
bash "$ROOT/scripts/build_native.sh"

echo "== [2/5] unittest suite =="
python3 -m tidalnet test

echo "== [3/5] acceptance suite (20 checks incl. perf) =="
python3 -m tidalnet verify

echo "== [4/5] 4-worker HTTP server smoke + load gate on port $PORT_A =="
port_free_or_die "$PORT_A"
python3 -m tidalnet serve --host 127.0.0.1 --port "$PORT_A" \
  --workers "$HTTP_WORKERS" >"$LOG_A" 2>&1 &
SRV_A_PID=$!
wait_health "http://127.0.0.1:$PORT_A" "$LOG_A" "$SRV_A_PID"
BASE_A="http://127.0.0.1:$PORT_A"

curl -sf "$BASE_A/" -o /tmp/tidalnet_ui.html
grep -q "潮汐车道" /tmp/tidalnet_ui.html
grep -q 'id="map"' /tmp/tidalnet_ui.html
echo "  UI index served ($(wc -c < /tmp/tidalnet_ui.html) bytes)"

curl -sf "$BASE_A/api/state?compact=1" -o /tmp/tidalnet_state.json
python3 -I - <<'PY'
import json
d = json.load(open('/tmp/tidalnet_state.json', encoding='utf-8'))
assert d['n_nodes'] == 54 and d['n_edges'] == 186 and len(d['stations']) == 14, d
assert d['flip_s'] == 27000.0, d
print(f"  compact state ok: {d['n_nodes']} nodes / {d['n_edges']} edges / {len(d['stations'])} stations")
PY

curl -sf "$BASE_A/api/scenarios" -o /tmp/tidalnet_scenarios.json
if grep -q 'NaN' /tmp/tidalnet_scenarios.json; then
  echo "scenarios response contains bare NaN (not strict JSON)" >&2
  exit 1
fi
python3 -I - <<'PY'
import json
def reject(c):
    raise ValueError(c)
d = json.loads(open('/tmp/tidalnet_scenarios.json', encoding='utf-8').read(),
                parse_constant=reject)
assert d['count'] == 18, d
print("  scenarios strict-JSON ok: 18")
PY

curl -sf -X POST "$BASE_A/api/query" -H 'Content-Type: application/json' \
  --data '{"o":"ST_SOUTH_HUB","d":"ST_NORTH_HUB","depart":"07:29:55"}' \
  -o /tmp/tidalnet_query.json
python3 -I - <<'PY'
import json
d = json.load(open('/tmp/tidalnet_query.json', encoding='utf-8'))
assert d['status'] == 'ok', d
assert len(d['edges']) == 8 and all(d['legal']), d
assert abs(d['duration_s'] - 82.83) <= 0.1, d
print(f"  mid-flip query ok: {d['duration_s']}s, arrival {d['clock_arrival']}, engine={d['engine']}")
PY

echo "  HTTP load gate: ${HTTP_QUERIES} queries / concurrency ${HTTP_CONC} =="
python3 -m tidalnet bench --http "$BASE_A" --queries "$HTTP_QUERIES" \
  --concurrency "$HTTP_CONC" | tee /tmp/tidalnet_http_bench.json

echo "== [5/5] 1-worker control-plane smoke on port $PORT_B =="
port_free_or_die "$PORT_B"
python3 -m tidalnet serve --host 127.0.0.1 --port "$PORT_B" \
  --workers 1 >"$LOG_B" 2>&1 &
SRV_B_PID=$!
wait_health "http://127.0.0.1:$PORT_B" "$LOG_B" "$SRV_B_PID"
BASE_B="http://127.0.0.1:$PORT_B"

curl -sf -X POST "$BASE_B/api/reversal" -H 'Content-Type: application/json' \
  --data '{"flip":"07:45:00"}' -o /tmp/tidalnet_flip.json
python3 -I - <<'PY'
import json
d = json.load(open('/tmp/tidalnet_flip.json', encoding='utf-8'))
assert d['flip_s'] == 27900.0 and d['flip_clock'] == '07:45:00', d
print("  reversal reconfiguration ok: 07:45:00")
PY

curl -sf -X POST "$BASE_B/api/train" -H 'Content-Type: application/json' \
  --data '{"mode":"compare","skews":[5,-3]}' -o /tmp/tidalnet_train.json
python3 -I - <<'PY'
import json
d = json.load(open('/tmp/tidalnet_train.json', encoding='utf-8'))
c = d['compare']
assert c['pass'] and c['compared'] == 90, c
assert c['max_gap_min'] <= 0.04, c
print(f"  train compare ok: max_gap={c['max_gap_min']} min over {c['compared']} trips")
PY

curl -sf -X POST "$BASE_B/api/announce" -H 'Content-Type: application/json' \
  --data '{}' -o /tmp/tidalnet_announce.json
python3 -I - <<'PY'
import json
d = json.load(open('/tmp/tidalnet_announce.json', encoding='utf-8'))
v, r = d['version'], d['reverify']
assert v['added_edge_ids'] == [186, 187], v
assert len(v['changed_edge_ids']) == 18, v
assert r['total_routes'] == 110 and r['invalid_under_new_version'] == 0, r
print(f"  announce/reverify ok: changed={len(v['changed_edge_ids'])} "
      f"affected={r['affected']} replanned={r['replanned']} invalid=0")
PY

curl -sf "$BASE_B/api/state?version=v2" -o /tmp/tidalnet_v2.json
python3 -I - <<'PY'
import json
d = json.load(open('/tmp/tidalnet_v2.json', encoding='utf-8'))
assert len(d['edges']) == 188, len(d['edges'])
print("  v2 map served: 188 directed edges")
PY

echo
echo "ALL CHECKS PASSED: native build, unit tests, acceptance 20/20,"
echo "HTTP QPS/P95 gate, UI asset and control-plane APIs."
