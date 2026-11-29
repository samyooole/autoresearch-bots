#!/usr/bin/env bash
# Start the station, the push plant and the hand-written push teacher.
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUA_ROOT="${RUA_ROOT:-$(cd "$REPOSITORY_ROOT/../rua" && pwd)}"
export RUA_ROOT

WORK_DIRECTORY="$(mktemp -d /tmp/ar-st-XXXXXX)"
EPISODE_DIRECTORY="$(mktemp -d /tmp/ar-push-XXXXXX)"
DURATION_SECONDS="${DURATION_SECONDS:-12}"
PROGRAM="${PROGRAM:-$REPOSITORY_ROOT/examples/push_teacher.py}"
BLOCK_START="${BLOCK_START:-0.2,0,0.02}"
HIDDEN_MASS="${HIDDEN_MASS:-random}"
TARGET="${TARGET:-0.2,0.06,0.02}"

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

env PYTHONPATH="$REPOSITORY_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
    AUTORESEARCH_EPISODE_DIR="$EPISODE_DIRECTORY" \
    HEBBIAN_STATION_URL="http://127.0.0.1:8792" \
    uv run --project "$REPOSITORY_ROOT" python \
    "$PROGRAM" \
    >"$EPISODE_DIRECTORY/teacher.log" 2>&1 || true

wait "$PLANT_PID" 2>/dev/null || true

echo "episode: $EPISODE_DIRECTORY"
echo "teacher log:"
cat "$EPISODE_DIRECTORY/teacher.log"
echo "record:"
cat "$EPISODE_DIRECTORY/episode.json" 2>/dev/null || echo "missing"
