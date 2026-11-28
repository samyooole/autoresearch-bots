#!/usr/bin/env bash
# Start the RUA station, the MuJoCo plant, and the baseline teacher for one episode.
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUA_ROOT="${RUA_ROOT:-$(cd "$REPOSITORY_ROOT/../rua" && pwd)}"
export RUA_ROOT

# Unix socket paths have a short limit on macOS. Keep the station work directory
# under /tmp, as the RUA station does by default.
WORK_DIRECTORY="${WORK_DIRECTORY:-$(mktemp -d /tmp/ar-st-XXXXXX)}"
EPISODE_DIRECTORY="${EPISODE_DIRECTORY:-$(mktemp -d /tmp/ar-ep-XXXXXX)}"
mkdir -p "$EPISODE_DIRECTORY"
export EPISODE_DIRECTORY

STATION_LOG="$EPISODE_DIRECTORY/station.log"
PLANT_LOG="$EPISODE_DIRECTORY/plant.log"
TEACHER_LOG="$EPISODE_DIRECTORY/teacher.log"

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

echo "station work directory: $WORK_DIRECTORY"
echo "episode directory: $EPISODE_DIRECTORY"

"${RUA_COMMAND[@]}" serve \
    --local-only-no-remote-cameras \
    --profile "$REPOSITORY_ROOT/profiles/single.toml" \
    --work-directory "$WORK_DIRECTORY" \
    >"$STATION_LOG" 2>&1 &
STATION_PID=$!

for _ in $(seq 1 300); do
    if [[ -f "$WORK_DIRECTORY/.simulator-arms.json" ]]; then
        break
    fi
    if ! kill -0 "$STATION_PID" 2>/dev/null; then
        echo "station exited early; see $STATION_LOG" >&2
        exit 1
    fi
    sleep 0.1
done

if [[ ! -f "$WORK_DIRECTORY/.simulator-arms.json" ]]; then
    echo "station did not publish simulator arms; see $STATION_LOG" >&2
    exit 1
fi

BALL_START="${BALL_START:-0.2,0,0.03}"
BALL_VELOCITY="${BALL_VELOCITY:-0,0,0}"
DURATION_SECONDS="${DURATION_SECONDS:-10}"
TEACHER_SPEED="${TEACHER_SPEED:-0.2}"
TEACHER_LEAD="${TEACHER_LEAD:-0}"
TEACHER="${TEACHER:-baseline}"
INTERCEPT_Y="${INTERCEPT_Y:-0.0}"
LAUNCH="${LAUNCH:-static}"
RELEASE_DELAY="${RELEASE_DELAY:-3.0}"
RELEASE_ANGLE="${RELEASE_ANGLE:--0.5}"
PENDULUM_TARGET="${PENDULUM_TARGET:-}"
WINDOW_MIN_Y="${WINDOW_MIN_Y:--0.02}"
WINDOW_MAX_Y="${WINDOW_MAX_Y:-0.03}"

uv run --project "$REPOSITORY_ROOT" python -m autoresearch_bots.sim.run_plant \
    --socket-directory "$WORK_DIRECTORY" \
    --episode-directory "$EPISODE_DIRECTORY" \
    --launch "$LAUNCH" \
    --ball-start "$BALL_START" \
    --ball-velocity "$BALL_VELOCITY" \
    --release-delay "$RELEASE_DELAY" \
    --release-angle "$RELEASE_ANGLE" \
    --window-min-y "$WINDOW_MIN_Y" \
    --window-max-y "$WINDOW_MAX_Y" \
    --duration-seconds "$DURATION_SECONDS" \
    >"$PLANT_LOG" 2>&1 &
PLANT_PID=$!

case "$TEACHER" in
    timed)
        TEACHER_MODULE=autoresearch_bots.teacher.timed_sequence
        TEACHER_EXTRA=(--intercept-y "$INTERCEPT_Y")
        ;;
    pendulum)
        TEACHER_MODULE=autoresearch_bots.teacher.preposition
        if [[ -n "$PENDULUM_TARGET" ]]; then
            TEACHER_EXTRA=(--target "$PENDULUM_TARGET")
        else
            TEACHER_EXTRA=()
        fi
        ;;
    *)
        TEACHER_MODULE=autoresearch_bots.teacher.baseline
        TEACHER_EXTRA=(--lead-seconds "$TEACHER_LEAD")
        ;;
esac

TEACHER_ARGS=(--episode-directory "$EPISODE_DIRECTORY"
    --speed-radians-per-second "$TEACHER_SPEED")
if [[ ${#TEACHER_EXTRA[@]} -gt 0 ]]; then
    TEACHER_ARGS+=("${TEACHER_EXTRA[@]}")
fi
uv run --project "$REPOSITORY_ROOT" python -m "$TEACHER_MODULE" \
    "${TEACHER_ARGS[@]}" \
    >"$TEACHER_LOG" 2>&1 &
TEACHER_PID=$!

wait "$TEACHER_PID" || true
wait "$PLANT_PID" || true

echo "teacher log:"
cat "$TEACHER_LOG"
echo "plant log:"
cat "$PLANT_LOG"
echo "episode record:"
cat "$EPISODE_DIRECTORY/episode.json" 2>/dev/null || echo "missing"
