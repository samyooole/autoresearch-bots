#!/usr/bin/env bash
# Start the station and the plant, run one teacher program, then print its episode.
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUA_ROOT="${RUA_ROOT:-$(cd "$REPOSITORY_ROOT/../rua" && pwd)}"
export RUA_ROOT

PROGRAM=""
EPISODE_DIRECTORY=""
LAUNCH="${LAUNCH:-pendulum}"
RELEASE_DELAY="${RELEASE_DELAY:-3.0}"
RELEASE_ANGLE="${RELEASE_ANGLE:--0.5}"
DURATION_SECONDS="${DURATION_SECONDS:-8}"
PROGRAM_TIMEOUT="${PROGRAM_TIMEOUT:-60}"
WINDOW_MIN_Y="${WINDOW_MIN_Y:--0.02}"
WINDOW_MAX_Y="${WINDOW_MAX_Y:-0.03}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --program) PROGRAM="$2"; shift 2 ;;
        --episode-directory) EPISODE_DIRECTORY="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$PROGRAM" || -z "$EPISODE_DIRECTORY" ]]; then
    echo "usage: run_program.sh --program PATH --episode-directory PATH" >&2
    exit 2
fi

WORK_DIRECTORY="$(mktemp -d /tmp/ar-st-XXXXXX)"
mkdir -p "$EPISODE_DIRECTORY"
STATION_LOG="$EPISODE_DIRECTORY/station.log"
PLANT_LOG="$EPISODE_DIRECTORY/plant.log"
PROGRAM_LOG="$EPISODE_DIRECTORY/program.log"

cleanup() {
    if [[ -n "${STATION_PID:-}" ]]; then
        kill "$STATION_PID" 2>/dev/null || true
        wait "$STATION_PID" 2>/dev/null || true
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
    >"$STATION_LOG" 2>&1 &
STATION_PID=$!

for _ in $(seq 1 300); do
    [[ -f "$WORK_DIRECTORY/.simulator-arms.json" ]] && break
    sleep 0.1
done

uv run --project "$REPOSITORY_ROOT" python -m autoresearch_bots.sim.run_plant \
    --socket-directory "$WORK_DIRECTORY" \
    --episode-directory "$EPISODE_DIRECTORY" \
    --launch "$LAUNCH" \
    --release-delay "$RELEASE_DELAY" \
    --release-angle "$RELEASE_ANGLE" \
    --window-min-y "$WINDOW_MIN_Y" \
    --window-max-y "$WINDOW_MAX_Y" \
    --duration-seconds "$DURATION_SECONDS" \
    >"$PLANT_LOG" 2>&1 &
PLANT_PID=$!

for _ in $(seq 1 300); do
    [[ -f "$EPISODE_DIRECTORY/ball_state.json" ]] && break
    sleep 0.1
done

if command -v timeout >/dev/null 2>&1; then
    TIMEOUT_COMMAND=(timeout "$PROGRAM_TIMEOUT")
elif command -v gtimeout >/dev/null 2>&1; then
    TIMEOUT_COMMAND=(gtimeout "$PROGRAM_TIMEOUT")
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
"${COMMAND[@]}" >"$PROGRAM_LOG" 2>&1 || true

wait "$PLANT_PID" 2>/dev/null || true

echo "program log:"
cat "$PROGRAM_LOG"
echo "episode record:"
cat "$EPISODE_DIRECTORY/episode.json" 2>/dev/null || echo "missing"
