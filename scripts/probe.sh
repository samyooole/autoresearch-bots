#!/usr/bin/env bash
# Start the station and plant, then print a reachability grid. No motion.
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUA_ROOT="${RUA_ROOT:-$(cd "$REPOSITORY_ROOT/../rua" && pwd)}"
export RUA_ROOT

WORK_DIRECTORY="$(mktemp -d /tmp/ar-pr-XXXXXX)"
EPISODE_DIRECTORY="$(mktemp -d /tmp/ar-pe-XXXXXX)"

cleanup() {
    if [[ -n "${STATION_PID:-}" ]]; then
        kill "$STATION_PID" 2>/dev/null || true
    fi
    if [[ -n "${PLANT_PID:-}" ]]; then
        kill "$PLANT_PID" 2>/dev/null || true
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
    --duration-seconds 60 \
    >"$EPISODE_DIRECTORY/plant.log" 2>&1 &
PLANT_PID=$!

for _ in $(seq 1 300); do
    [[ -f "$EPISODE_DIRECTORY/ball_state.json" ]] && break
    sleep 0.1
done

uv run --project "$REPOSITORY_ROOT" python -m autoresearch_bots.teacher.probe
