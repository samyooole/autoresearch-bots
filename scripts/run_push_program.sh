#!/usr/bin/env bash
# Start the station and push plant, run one teacher program, print its episode.
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUA_ROOT="${RUA_ROOT:-$(cd "$REPOSITORY_ROOT/../rua" && pwd)}"
export RUA_ROOT

PROGRAM=""
EPISODE_DIRECTORY=""
DURATION_SECONDS="${DURATION_SECONDS:-12}"
BLOCK_START="${BLOCK_START:-0.2,0,0.02}"
HIDDEN_MASS="${HIDDEN_MASS:-random}"
TARGET="${TARGET:-0.2,0.06,0.02}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --program) PROGRAM="$2"; shift 2 ;;
        --episode-directory) EPISODE_DIRECTORY="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
if [[ -z "$PROGRAM" || -z "$EPISODE_DIRECTORY" ]]; then
    echo "usage: run_push_program.sh --program PATH --episode-directory PATH" >&2
    exit 2
fi

WORK_DIRECTORY="$(mktemp -d /tmp/ar-st-XXXXXX)"
mkdir -p "$EPISODE_DIRECTORY"

cleanup() {
    if [[ -n "${STATION_PID:-}" ]]; then
        pkill -P "$STATION_PID" 2>/dev/null || true
        kill "$STATION_PID" 2>/dev/null || true
        wait "$STATION_PID" 2>/dev/null || true
        pkill -f "$WORK_DIRECTORY" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if [[ -x "$RUA_ROOT/.venv/bin/rua" ]]; then
    RUA_COMMAND=("$RUA_ROOT/.venv/bin/rua")
else
    RUA_COMMAND=(uv run --project "$RUA_ROOT" rua)
fi

"${RUA_COMMAND[@]}" serve \
    --local-only-no-remote-cameras \
    --profile "$REPOSITORY_ROOT/profiles/single.toml" \
    --work-directory "$WORK_DIRECTORY" \
    >"$EPISODE_DIRECTORY/station.log" 2>&1 &
STATION_PID=$!

for _ in $(seq 1 300); do
    [[ -f "$WORK_DIRECTORY/.simulator-arms.json" ]] && break
    sleep 0.1
done

uv run --project "$REPOSITORY_ROOT" python -m autoresearch_bots.sim.run_push_plant \
    --socket-directory "$WORK_DIRECTORY" \
    --episode-directory "$EPISODE_DIRECTORY" \
    --block-start "$BLOCK_START" \
    --hidden-mass "$HIDDEN_MASS" \
    --target "$TARGET" \
    --duration-seconds "$DURATION_SECONDS" \
    >"$EPISODE_DIRECTORY/plant.log" 2>&1 &
PLANT_PID=$!

for _ in $(seq 1 300); do
    [[ -f "$EPISODE_DIRECTORY/scene_state.json" ]] && break
    sleep 0.1
done

if command -v timeout >/dev/null 2>&1; then
    TIMEOUT_COMMAND=(timeout 60)
elif command -v gtimeout >/dev/null 2>&1; then
    TIMEOUT_COMMAND=(gtimeout 60)
else
    TIMEOUT_COMMAND=()
fi
COMMAND=(env
    PYTHONPATH="$REPOSITORY_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
    AUTORESEARCH_EPISODE_DIR="$EPISODE_DIRECTORY"
    HEBBIAN_STATION_URL="http://127.0.0.1:8792")
if [[ ${#TIMEOUT_COMMAND[@]} -gt 0 ]]; then
    COMMAND+=("${TIMEOUT_COMMAND[@]}")
fi
COMMAND+=(uv run --project "$REPOSITORY_ROOT" python "$PROGRAM")
"${COMMAND[@]}" >"$EPISODE_DIRECTORY/program.log" 2>&1 || true

wait "$PLANT_PID" 2>/dev/null || true
echo "program log:"
cat "$EPISODE_DIRECTORY/program.log"
echo "record:"
cat "$EPISODE_DIRECTORY/episode.json" 2>/dev/null || echo "missing"
