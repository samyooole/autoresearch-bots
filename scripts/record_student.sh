#!/usr/bin/env bash
# Run the student and record the plant's overview and wrist cameras to MP4.
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUA_ROOT="${RUA_ROOT:-$(cd "$REPOSITORY_ROOT/../rua" && pwd)}"
export RUA_ROOT

EPISODE_DIRECTORY="$REPOSITORY_ROOT/artifacts/student/record/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$EPISODE_DIRECTORY"
WORK_DIRECTORY="$(mktemp -d /tmp/ar-st-XXXXXX)"

RELEASE_ANGLE="${RELEASE_ANGLE:--0.5}"
RELEASE_DELAY="${RELEASE_DELAY:-2.6}"
DURATION_SECONDS="${DURATION_SECONDS:-12}"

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

uv run --project "$REPOSITORY_ROOT" python -m autoresearch_bots.sim.run_plant \
    --socket-directory "$WORK_DIRECTORY" \
    --episode-directory "$EPISODE_DIRECTORY" \
    --launch pendulum \
    --release-delay "$RELEASE_DELAY" \
    --release-angle "$RELEASE_ANGLE" \
    --duration-seconds "$DURATION_SECONDS" \
    --record-frames \
    >"$EPISODE_DIRECTORY/plant.log" 2>&1 &
PLANT_PID=$!

for _ in $(seq 1 300); do
    [[ -f "$EPISODE_DIRECTORY/ball_state.json" ]] && break
    sleep 0.1
done

env PYTHONPATH="$REPOSITORY_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
    AUTORESEARCH_EPISODE_DIR="$EPISODE_DIRECTORY" \
    AUTORESEARCH_BALL_SOURCE=camera \
    HEBBIAN_STATION_URL="http://127.0.0.1:8792" \
    uv run --project "$REPOSITORY_ROOT" python \
    "$REPOSITORY_ROOT/examples/student_program.py" \
    >"$EPISODE_DIRECTORY/student.log" 2>&1 || true

wait "$PLANT_PID" 2>/dev/null || true

for camera in overview wrist; do
    if [[ -f "$EPISODE_DIRECTORY/frames/$camera-00000.jpg" ]]; then
        ffmpeg -y -loglevel error -framerate 10 \
            -i "$EPISODE_DIRECTORY/frames/$camera-%05d.jpg" \
            -c:v libx264 -pix_fmt yuv420p \
            "$EPISODE_DIRECTORY/$camera.mp4"
    fi
done

echo "episode: $EPISODE_DIRECTORY"
echo "overview: $EPISODE_DIRECTORY/overview.mp4"
echo "wrist: $EPISODE_DIRECTORY/wrist.mp4"
echo "student log:"
cat "$EPISODE_DIRECTORY/student.log"
echo "record:"
cat "$EPISODE_DIRECTORY/episode.json" 2>/dev/null | tail -20 || echo "missing"
