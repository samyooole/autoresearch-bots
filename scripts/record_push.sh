#!/usr/bin/env bash
# Record one push episode to MP4.
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUA_ROOT="${RUA_ROOT:-$(cd "$REPOSITORY_ROOT/../rua" && pwd)}"
export RUA_ROOT

EPISODE_DIRECTORY="$REPOSITORY_ROOT/artifacts/student/push_record/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$EPISODE_DIRECTORY"
WORK_DIRECTORY="$(mktemp -d /tmp/ar-st-XXXXXX)"

BLOCK_START="${BLOCK_START:-0.2,0,0.02}"
TARGET="${TARGET:-0.2,0.06,0.02}"
HIDDEN_MASS="${HIDDEN_MASS:-random}"
DURATION_SECONDS="${DURATION_SECONDS:-40}"
PROGRAM="${PROGRAM:-$REPOSITORY_ROOT/examples/push_student_program.py}"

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
    --record-frames \
    >"$EPISODE_DIRECTORY/plant.log" 2>&1 &
PLANT_PID=$!

for _ in $(seq 1 300); do
    [[ -f "$EPISODE_DIRECTORY/scene_state.json" ]] && break
    sleep 0.1
done

env PYTHONPATH="$REPOSITORY_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
    AUTORESEARCH_EPISODE_DIR="$EPISODE_DIRECTORY" \
    HEBBIAN_STATION_URL="http://127.0.0.1:8792" \
    uv run --project "$REPOSITORY_ROOT" python "$PROGRAM" \
    >"$EPISODE_DIRECTORY/program.log" 2>&1 || true

wait "$PLANT_PID" 2>/dev/null || true

for camera in overview wrist; do
    if [[ -f "$EPISODE_DIRECTORY/frames/$camera-00000.jpg" ]]; then
        ffmpeg -y -loglevel error -framerate 5 \
            -i "$EPISODE_DIRECTORY/frames/$camera-%05d.jpg" \
            -c:v libx264 -pix_fmt yuv420p \
            "$EPISODE_DIRECTORY/$camera.mp4"
    fi
done

echo "episode: $EPISODE_DIRECTORY"
echo "overview: $EPISODE_DIRECTORY/overview.mp4"
echo "record:"
cat "$EPISODE_DIRECTORY/episode.json" 2>/dev/null | tail -14 || echo "missing"
