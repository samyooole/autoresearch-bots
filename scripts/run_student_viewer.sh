#!/usr/bin/env bash
# Watch the student run in the RUA web viewer.
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUA_ROOT="${RUA_ROOT:-$(cd "$REPOSITORY_ROOT/../rua" && pwd)}"
export RUA_ROOT

WORK_DIRECTORY="$(mktemp -d /tmp/ar-st-XXXXXX)"
EPISODE_DIRECTORY="$(mktemp -d /tmp/ar-vw-XXXXXX)"
STATION_LOG="$EPISODE_DIRECTORY/station.log"
PLANT_LOG="$EPISODE_DIRECTORY/plant.log"
VIEWER_LOG="$EPISODE_DIRECTORY/viewer.log"
STUDENT_LOG="$EPISODE_DIRECTORY/student.log"

RELEASE_DELAY="${RELEASE_DELAY:-3.0}"
RELEASE_ANGLE="${RELEASE_ANGLE:--0.5}"
DURATION_SECONDS="${DURATION_SECONDS:-30}"
VIEWER_URL="${VIEWER_URL:-http://127.0.0.1:8793/viewer/}"
VIEWER_PAUSE="${VIEWER_PAUSE:-1}"
VIEWER_OPEN="${VIEWER_OPEN:-1}"
PLANT_VIEWER="${PLANT_VIEWER:-0}"

cleanup() {
    if [[ -n "${VIEWER_PID:-}" ]]; then
        pkill -P "$VIEWER_PID" 2>/dev/null || true
        kill "$VIEWER_PID" 2>/dev/null || true
    fi
    pkill -f "examples/typescript/viewer/server/src/main.ts" 2>/dev/null || true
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
    >"$STATION_LOG" 2>&1 &
STATION_PID=$!

for _ in $(seq 1 300); do
    [[ -f "$WORK_DIRECTORY/.simulator-arms.json" ]] && break
    sleep 0.1
done

RELEASE_FILE="$EPISODE_DIRECTORY/release"

PLANT_COMMAND=(uv run --project "$REPOSITORY_ROOT" python)
PLANT_ARGS=(-m autoresearch_bots.sim.run_plant
    --socket-directory "$WORK_DIRECTORY"
    --episode-directory "$EPISODE_DIRECTORY"
    --launch pendulum
    --release-delay "$RELEASE_DELAY"
    --release-angle "$RELEASE_ANGLE"
    --release-after-file "$RELEASE_FILE"
    --duration-seconds "$DURATION_SECONDS")
BALL_SOURCE="${BALL_SOURCE:-camera}"
if [[ "$PLANT_VIEWER" == "1" ]]; then
    PLANT_COMMAND=(uv run --project "$REPOSITORY_ROOT" mjpython)
    PLANT_ARGS+=(--viewer --no-cameras)
    BALL_SOURCE=truth
fi
"${PLANT_COMMAND[@]}" "${PLANT_ARGS[@]}" >"$PLANT_LOG" 2>&1 &
PLANT_PID=$!

for _ in $(seq 1 300); do
    [[ -f "$EPISODE_DIRECTORY/ball_state.json" ]] && break
    sleep 0.1
done

HEBBIAN_STATION_URL="http://127.0.0.1:8792" \
    pnpm --dir "$RUA_ROOT" start:viewer >"$VIEWER_LOG" 2>&1 &
VIEWER_PID=$!

for _ in $(seq 1 300); do
    if curl -fsS "$VIEWER_URL" >/dev/null 2>&1; then
        break
    fi
    sleep 0.1
done

echo "Viewer: $VIEWER_URL"
echo "Episode: $EPISODE_DIRECTORY"
if [[ "$VIEWER_OPEN" == "1" ]] && command -v open >/dev/null 2>&1; then
    open "$VIEWER_URL" || true
fi
if [[ "$VIEWER_PAUSE" == "1" ]]; then
    read -r -p "Open the viewer, then press Enter to run. " _
fi

env PYTHONPATH="$REPOSITORY_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
    AUTORESEARCH_EPISODE_DIR="$EPISODE_DIRECTORY" \
    AUTORESEARCH_BALL_SOURCE="$BALL_SOURCE" \
    HEBBIAN_STATION_URL="http://127.0.0.1:8792" \
    uv run --project "$REPOSITORY_ROOT" python \
    "$REPOSITORY_ROOT/examples/student_program.py" \
    >"$STUDENT_LOG" 2>&1 || true

touch "$RELEASE_FILE"
wait "$PLANT_PID" 2>/dev/null || true

echo "student log:"
cat "$STUDENT_LOG"
echo "episode record:"
cat "$EPISODE_DIRECTORY/episode.json" 2>/dev/null || echo "missing"
