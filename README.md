# Autoresearch bots: initial research spike

## Question

Can a language model that writes Python act as a teacher for a fast ONNX policy
on a real robot?

The model is not in the control loop. It proposes controller programs offline.
Each program runs in simulation, a frozen scorer measures the result, and the
best programs generate data for a policy that runs at control rate.

## Architecture answer

Do not wrap ORA around RUA.

ORA is a reference for code mode. Its harness owns its own tools, its own
planning and its own per-tick rig. RUA's station owns motion, admission and the
control loop. Running both in the same control path creates two controllers and
a bridge between them. The first spike does not need that risk.

Use ORA in two limited ways:

1. Read its sandbox, prompt, library card and `ora_lib` geometry as a design
   reference.
2. If you want a fast prototype, run the teacher loop inside ORA's own
   simulation first. Then port the teacher program to the RUA SDK. Do not run
   ORA and RUA together in the first spike.

Use MuJoCo for simulation. RUA defines a public plant protocol, and the
`examples/mujoco_sim` fixture already simulates an SO-101 with a table, an
overview camera and wrist cameras. The same station API serves simulation and
hardware.

The pieces are:

| Piece | Owner | Job |
| --- | --- | --- |
| RUA station | RUA | Control leases, admission, action sequences, ONNX policy adapter |
| MuJoCo plant | This repo | Physics, cameras, ball, contact |
| Teacher | This repo | LLM-written Python that acts through the RUA SDK |
| Scorer | This repo, frozen | One number per episode, no LLM access |
| Student | This repo | Camera policy that runs as a station client; ONNX is a later option |

## Current skeleton

The walking skeleton runs end to end. The RUA station starts with a local
SO-101 profile, the MuJoCo plant supplies the arm, the ball and the cameras,
the teacher sends a target, and the scorer writes one episode record.

Four teachers exist:

- `baseline` sends one pose target and waits. It succeeds on a stationary ball.
- `timed` predicts the intercept, builds a timed action sequence, and submits
  it. It succeeds on a ball moving at 0.05 m/s along the intercept line.
- `preposition` moves to the pendulum intercept before release and waits for
  the ball to swing through.
- `llm` asks DeepSeek for one Python program, runs it in a subprocess, and
  scores the episode.

The scorer uses the true distance between the ball and the gripper fingers, not
the tool frame. Success means contact within 5 mm while the ball is inside the
intercept window. The tool frame is the midpoint between the fingers, so a
tool-frame distance understates a real touch.

Setup:

```sh
uv sync
cp .env.example .env    # then add DEEPSEEK_API_KEY
```

Run a stationary ball:

```sh
./scripts/run_episode.sh
```

Run the pendulum with the hand-written preposition teacher:

```sh
LAUNCH=pendulum TEACHER=pendulum ./scripts/run_episode.sh
```

Run the LLM teacher:

```sh
uv run python -m autoresearch_bots.teacher.llm_loop --attempts 3
```

Run the five-episode comparison:

```sh
uv run python scripts/compare.py
```

It runs the constant program, the hand-written preposition teacher and the LLM
teacher on the same five episodes. The episodes are fixed in `scripts/compare.py`
with release angles from -0.6 to -0.45 rad and delays from 1.8 to 3.0 s. It writes
`artifacts/comparison/<run>/comparison.json` and prints a summary.

The LLM loop writes each attempt to `artifacts/llm-teacher/<run>/attempt-XX/`.
It starts a fresh station and plant for each attempt. It randomizes the release
angle and the release delay unless you pass them.

On one fixed episode with release angle -0.58 and release delay 2.8 s:

- The constant program aimed at `(0.2, 0, 0.08)` failed with a 9.8 mm contact.
- The hand-written preposition teacher succeeded with a -7.2 mm contact.
- The DeepSeek program succeeded with a 0.25 mm contact. It read the window,
  computed a target on the swing, previewed it, and moved there.

On the positive episode with release angle +0.5 and delay 2.4 s, the
hand-written teacher fails. The LLM found a working program on attempts 1 and 2
of a three-attempt run. Attempt 0 failed at 57 mm. Attempt 1 passed at -5.8 mm
and attempt 2 at -8.5 mm. The successful program searches candidate window
points, approach directions and jaw yaw until a move completes. It is saved at
`examples/llm_positive_baseline.py`. This is the first case where the LLM beats
the hand-written rule on the same episode.

The teacher API is `src/autoresearch_bots/teacher/api.py`, and the import a
program uses is `from rua_teacher import Robot`. The prompt is
`teacher/prompt.py`. The subprocess runner is `teacher/sandbox.py`.
`scripts/run_program.sh` starts the station and plant for one program.

The teacher can now use a camera estimate. `robot.task()` returns the release
state and the pendulum geometry. `robot.estimate()` finds the red ball in the
overview frame and projects it onto the pendulum plane at `x = 0.2`. At rest the estimate was
within about 1 mm of the plant's ground truth. `robot.ball()` remains a debug
view and the prompt forbids it.

The script reads the RUA checkout from `RUA_ROOT`, which defaults to `../rua`.
It writes the station, plant and teacher logs, and `episode.json`, to a short
`/tmp/ar-ep-*` directory. The short path keeps the Unix socket path under the
macOS limit.

Known limits of this skeleton:

- The teacher reads ground-truth ball state from `ball_state.json`. Camera
  perception is not connected yet.
- The local profile turns off the self-collision guard and lowers the surface
  guard to -0.05 m. RUA reports the folded rest pose as a shoulder-to-gripper
  collision, and the +y approach dips below the table. Turn both guards back on
  before any hardware work.
- The timed and preposition teachers fix the target before they submit. They do
  not correct during the sequence.
- The LLM sandbox is a timeout and a fixed API, not a security boundary.
- The perception uses the known pendulum plane, a red ball and the plant's
  camera calibration. It is a simulation shortcut. Occlusion, lighting and
  hardware calibration are not handled.
- The intercept window is a fixed 2.5 cm band just off the bottom. The ball can
  be released from either side, and the band moves to the release side. The band
  size and distance from the bottom do not vary yet.
- The arm's fingers are long. A tool pose that is reachable can still block the
  ball before the window. The current pivot and window avoid that, but a new
  window needs a trace check.

To find a reachable target, run `./scripts/probe.sh`. It starts the station and
plant, then prints a reachability grid for previews. No motion occurs.

## Framework and CLI

The framework is a task registry plus a small `autoresearch` command.

```sh
uv run autoresearch tasks
uv run autoresearch search push --prompt minimal --attempts 2
uv run autoresearch episode push --program examples/push_teacher.py --episode t0
```

The task contract is in `src/autoresearch_bots/framework/task.py`. A task has a
name, a kind, a description, a system prompt, an optional minimal prompt, a fixed
episode set, a `run_episode` function and a distance function. The registry has
the pendulum and the hidden-mass push.

The search evaluates every attempt on the task's three episodes. It passes the
program, the per-episode results and the program logs into the next attempt. It
saves the best program, the result and the full history under
`artifacts/search/<task>/<run>/`. The framework has a CPU-only test with a fake
task and a fake model, so the loop is tested without MuJoCo or the model API.

A two-attempt minimal-prompt push search through the CLI passed 3/3 on the fixed
light and heavy episodes both times. Attempt 0 had a 1.29 cm mean distance.
Attempt 1 saw the per-episode results and the program logs, and reached 0.33 cm.

Each episode runs in its own process group. A timeout kills the station and
plant with the runner, so a hung simulation cannot hold the search.

## Student pipeline

The teacher writes `observation.json` at its first decision: the camera
estimate, the arm state and the task. It also writes `target.json` with the
commanded target. The collector runs the positive LLM program and the negative
hand-written teacher over 12 episodes and writes
`artifacts/student/dataset.jsonl`. The label is the teacher's commanded target,
not the pose where the fingers happened to meet the ball.

`student/features.py` builds a 6-value geometry vector: the ball relative to the
pivot, the side, the pivot and the rod length. `student/train.py` fits a small
MLP with two 32-unit layers to predict the in-plane target `(y, z)`, and saves
`student.joblib` and `metadata.json`. `examples/student_program.py` loads the
model, reads the same observation, predicts the target, takes `x` from the
pendulum plane, and calls the same move path.

```sh
uv run python scripts/collect_dataset.py
uv run python -m autoresearch_bots.student.train
uv run python scripts/evaluate_student.py
```

The first student predicts one target pose and uses the free approach.

The first run collected 12 episodes, all successful. The compact model learns
the in-plane target `(y, z)` and takes `x` from the pendulum plane. On the
three test rows the RMSE was 5.3 mm, with 7.4 mm on y and 0.6 mm on z. On four
held-out episodes the student succeeded 3/4. The failed episode was a positive
release where the predicted target was inside the band but the single free-
approach move stopped short.

The held-out set is small and close to the training distribution. Treat the
result as a pipeline check, not a generalization claim.

## Watch the student in the RUA viewer

The RUA web viewer is another station client, so it needs no integration. One
script starts the station, the viewer, the plant and the student:

```sh
./scripts/run_student_viewer.sh
```

It starts the plant first, so the arm state and camera snapshots are live in
the viewer before you press Enter. The ball stays held until the student has
moved and the script releases it. Then it opens
`http://127.0.0.1:8793/viewer/`, waits for you to press Enter, and runs the
student. The default is a negative release, which the single-target student
handles. Use `RELEASE_ANGLE=0.5` to watch the positive side, where the free
approach can stop short.

The RUA viewer's 3D scene only draws the robot model. The plant's ball is not
part of the station state, so use the Cameras section for the overview frame
that shows the ball. For a 3D view of the ball, run with `PLANT_VIEWER=1`. That
opens the MuJoCo window with the ball, the arm and the table. The MuJoCo window
and the browser camera previews both use GL, so use the MuJoCo window when the
camera panel is enough.

The viewer needs the RUA build. The checkout already has `dist/viewer`. If the
viewer page does not load, run `pnpm --dir ../rua build` once.

## Next steps

1. Scale the dataset and the held-out set. The first model saw 12 episodes and
   four held-out episodes.
2. Run ablations: no camera estimate, no side feature, a linear model and a
   larger MLP.
3. Export the student to ONNX and run it inside RUA's policy adapter if it needs
   control rate.
4. Repeat the vertical slice on a second task, then extract the framework
   contracts.
5. Turn the self-collision and surface guards back on and validate the pose
   before any hardware work.

## The loop

1. The LLM writes a teacher program against a small robot API.
2. The program runs in a sandbox and controls the simulated arm through the
   RUA station.
3. The frozen scorer measures the episode.
4. The loop keeps the best programs and the traces.
5. The best programs generate rollouts with randomized conditions.
6. A student policy trains on the rollouts.
7. The student runs as a station client and outputs a target. ONNX is a later
   option.
8. The student is scored on the same task.

The LLM is a teacher and a program search engine. It is never a real-time
controller.

The loop in `teacher/llm_loop.py` is a small search. For each attempt it asks the
model, runs one episode, scores it, and adds the program, the score and the
program log to the next prompt. It saves the best program as
`best_program.py`. It is not a population search and it does not retry a whole
episode set. The comparisons use one attempt per episode unless you pass
`--attempts N` for one episode.

## Why the student exists

A program that runs in Python is not automatically deployable at 50 Hz. The
student earns its place only if it is faster, more robust or easier to deploy
than the teacher program.

The student must see only what the deployed system has: camera frames, joint
state and the tool pose. It must not see the ball's ground-truth position. The
teacher uses ground truth as a training scaffold. That is a privileged teacher,
not a privileged student.

The first student runs in this repository as a station client. It reads camera
snapshots and the station state, and it outputs a target pose or a short action
sequence. RUA's controller executes the target, so the safe motion path stays the
same.

RUA's ONNX adapter is a later option. It takes `goal` (1x21: current tool pose
and target pose) and `history` (1x150: ten frames of joint position, velocity and
previous action), returns `action` (1x5), and runs at 50 Hz. It sees poses and
joints, not pixels. Moving a camera policy into that adapter is a separate
change. Do not add a ground-truth ball vector to the adapter.

## First task: pendulum interception

The task is to meet a ball on a pendulum swing.

Why this task:

- The ball moves, so a fixed target fails.
- The scorer is automatic and cheap.
- The setup is safe. There is no person in the workspace.
- It extends to catching, which is a harder follow-up.

Scene:

- One SO-101 arm on a table.
- A pendulum with a 0.2 m rod and a 3 cm ball, pivot at `(0.2, 0, 0.38)`.
- An intercept band just off the bottom on the side where the ball starts.
- An overview camera at `(0, -0.55, 0.55)` looking at the swing, and a wrist
  camera.
- A randomized release angle and release delay.

Teacher program:

1. Read the camera estimate and the task state.
2. Choose the ball's side and a point in the band, then compute its z.
3. Preview the point, then submit a timed move.
4. Wait for the ball to pass.

Student input and output:

- Input: the camera estimate, the joint state, the tool pose and the task.
- Output: a target pose in the pendulum plane.
- The student does not read the ball's ground truth.

Scorer:

- Success when the ball is within 5 mm of the gripper fingers and inside the
  band.
- Record the closest contact, the time of contact and the tool position.
- Fail on a protective stop or a lost ball.

## Second task: push

The push task exists to force a multi-step action on the same arm and station.
A 4 cm block starts at `(0.2, 0, 0.02)`. The target is `(0.2, 0.06, 0.02)`, with
a 1.5 cm tolerance. The teacher program approaches behind the block, pushes
slowly through it, and retreats. That is three poses, not one.

```sh
./scripts/run_push.sh
```

The hand-written teacher succeeds. The block finishes at `y = 0.0723`, 1.3 cm
from the target. The teacher uses the plant's ground-truth block state.

The LLM teacher also succeeds, and does better. On the push task it failed the
first attempt at 17.4 cm. The second attempt read the block error after each
push, pushed back when it overshot, and stopped at 0.97 cm. That program is
saved at `examples/llm_push_baseline.py`.

The push task is the first case where the LLM teacher beats the hand-written
baseline on a multi-step task. It also shows the next student problem: the
teacher is a feedback loop, not one fixed sequence, so the push student needs a
closed-loop policy or a sequence of pushes.

Closed-loop push student:

- The teacher loop now judges every attempt on three fixed episodes.
- Attempt 0 passed 3/3 at a 1.29 cm mean distance. Attempt 1 passed 3/3 at
  0.26 cm. The model saw the three per-episode logs and improved the program.
- The improved teacher collected four episodes with distances from 0.23 cm to
  0.52 cm, giving 58 decisions and eight push decisions.
- The student scripts the lift, approach and retreat, and learns only the push
  target `y`. It passed 2/3 held-out episodes: 0.86 cm and 1.03 cm, with one
  failure at 2.34 cm.

The earlier 4/4 was a small-sample result and did not reproduce. The stable
retry is 2/3. The teacher improvement is the stronger result.

The guard still matters. With eight push rows the MLP can extrapolate when the
block overshoots, so a fallback keeps the predicted target inside a 2 cm window
around the block and the target.

The useful decomposition is to script the skills and learn the decision. The
teacher loop improvement is the main result: per-episode feedback made the
program much more accurate.

## Gapped task: hidden mass

The push task now has a hidden variable. The plant sets the block mass to 0.02 kg
or 0.04 kg and does not put the mass in `robot.scene()`. The robot must find it
out.

A probe pushes the block 2 cm at speed 0.25. The block displacement gives the
push gain. The final command is `(target_y - block_y) / gain - 0.016`, where the
0.016 m subtraction corrects the overshoot.

- The hand-written probe teacher passes the light block at 1.44 cm and the heavy
  block at 1.37 cm.
- The LLM teacher probed too. Attempt 0 passed 3/3 at 0.86 cm. Attempt 1 passed
  3/3 at 0.26 cm.
- The program is at `examples/llm_probe_mass_teacher.py`.

This is the first self-contained gapped task. The robot probes the hidden
property, estimates it, and acts on the estimate. No person sets the hidden
variable, and the hidden value is not in the observation.

Prompt ablation:

- The guided prompt gives the probe recipe and the gain formula. Its best
  attempt passed 3/3 at 0.26 cm.
- The minimal prompt states only that the mass is hidden. It gives no probe
  recipe. It also passed 3/3, at 0.46 cm on the first attempt.
- The minimal model wrote a feedback loop: push, measure the block move, update
  a gain estimate, and repeat. It did not probe the mass explicitly. Feedback
  handled the hidden value.
- The minimal program is at `examples/llm_feedback_mass_teacher.py`.

The minimal result is the stronger evidence that the teacher can handle a gap
without being told the strategy. It chose feedback instead of the suggested
probe.

Gapped student:

- The feedback teacher collected four light and heavy episodes at 0.45 cm to
  0.56 cm, giving 92 decisions.
- The student trained on 12 push decisions. On fixed held-out episodes the
  heavy block passed at 0.53 cm. The light block failed at 2.2 cm and 4.0 cm.
- The light block is more responsive. The learned push plus the fallback
  oscillates on it. The teacher's feedback loop handles it; the small student
  does not.
- The episode limit was raised to 40 s. The light failures are policy, not the
  lease or the plant.

The next fix is to give the student the probe outcome as a feature. The student
currently sees only the block, target and tool. A scripted tap followed by the
measured block displacement would make the hidden mass observable before the
push, and the MLP could choose the push for the measured response.

## Constraints

1. Do not give the student the ball's ground truth. Its observation must be
   available at deployment.
2. Freeze the scorer before the first teacher run. The teacher loop must not
   read or edit it.
3. Use a bounded task family for training. The LLM can propose variants, but the
   student trains on a fixed distribution.
4. Require the teacher to use the current ball state, not a fixed target. A
   fixed target turns the student into a tape recorder.
5. Measure the teacher in Python before training. If the program is fast enough
   and succeeds, report that the policy was not needed.

## Repository layout

```text
autoresearch-bots/
  pyproject.toml
  README.md
  .env.example                   DeepSeek key and endpoint names
  profiles/                      Simulation-only SO-101 profile
  scripts/                       Runners, probes, comparisons, datasets, evaluation, viewer
  examples/                      Teacher programs and the student program
  src/rua_teacher.py             Import shim for model-written programs
  src/autoresearch_bots/
    config.py                    Paths, defaults and .env loading
    sim/                         MuJoCo environments, pendulum and push plants
    sim/_rua_fixture/            Vendored RUA MuJoCo fixture
    framework/                   Task registry, teacher search and CLI
    perception/                  Red-ball detection and plane projection
    scorer/                      Frozen metrics: pendulum contact and push distance
    student/                     Pendulum and push features, training and policies
    teacher/api.py               Small synchronous API for a program
    teacher/baseline.py          One-shot pose teacher
    teacher/timed_sequence.py    Constant-velocity timed teacher
    teacher/preposition.py       Pendulum pre-position teacher
    teacher/prompt.py            DeepSeek prompt
    teacher/sandbox.py           Subprocess runner
    teacher/llm_loop.py          Ask, run, score and repeat
    teacher/probe.py             Reachability grid
  tests/                         Scorer tests
  artifacts/                     Ignored: LLM attempts and traces
```

Keep the large artifacts out of Git. Keep the scorer in its own package with a
version string. Record the version with every episode.

## Phases

| Phase | Work | Deliverable | Exit condition |
| --- | --- | --- | --- |
| 0 | Task spec and frozen scorer | A number per episode | The scorer reproduces a fixed seed |
| 1 | Hand-written teacher | A working baseline | The arm meets the ball in simulation |
| 2 | Code-mode teacher | LLM programs and traces | The teacher improves over iterations |
| 3 | Camera perception | Ball estimate from frames | The teacher still meets the ball |
| 4 | Distillation | First MLP student | The student matches the teacher on held-out episodes |
| 5 | Optional deployment | ONNX adapter in RUA | The student runs at control rate with no trip |
| 6 | Negative control | Fixed pick-and-place | The report states whether code was enough |

## Experiments

E1. Teacher quality. Compare the hand-written preposition teacher and the LLM
teacher on the same pendulum. The first DeepSeek attempt succeeded on the first
try, so the next comparison needs a harder intercept or release angle to show a
difference.

E2. Distillation. Compare behavior cloning and DAgger. Vary the rollout count.

E3. Deployment. Compare three runners on the same task:

1. The teacher program in Python.
2. The teacher program ported to a station client.
3. The camera student as a station client.
4. The ONNX student, only if the student needs control rate.

Measure success, latency, jitter and tracking error.

E4. Negative control. Use a slow, fixed pick-and-place. If the student does not
beat the teacher, record that result.

E5. Generalization. Test unseen ball speeds, directions and camera latency.

## What success looks like

- The teacher score improves across iterations.
- The student tracks the teacher within a stated gap.
- The student sees only the camera estimate, the joint state and the task.
- The report includes one honest negative result.

A policy that only copies a slow program is not a success. A report that says
code was enough is a valid outcome.

## Risks

- The simulation-to-hardware gap. Motor delay, friction and camera noise differ.
- A brittle teacher. The student inherits the teacher's failures.
- Camera perception. The estimate is synthetic and clean. Occlusion, lighting
  and hardware calibration are not handled.
- Small dataset. The first student result is a pipeline check, not a
  generalization claim.
- Scorer hacking. The LLM can optimize the metric instead of the task.
- Data cost. Behavior cloning needs coverage of the variation.
- Safety on hardware. Start in simulation and add a physical stop before the
  first powered run.

## Non-goals

- A full handshake with a person.
- A full soccer match.
- A general vision-language-action model.
- Changes to RUA's station, controller or policy adapter in milestone 1.
- A fork of ORA.

## Open decisions

1. How large the dataset and the held-out set must be before the student result
   means anything.
2. Which ablation shows that the student needs the camera estimate.
3. Whether the student stays a station client or moves into RUA's ONNX adapter.
4. Which second task proves the framework contracts.
5. The first hardware milestone and the safety protocol.

## Dependencies

- RUA, pinned by version or git SHA. MIT license.
- MuJoCo, pinned. The RUA fixture uses version 4.0.1.
- NumPy, SciPy, scikit-learn, joblib and Pillow, pinned in the lockfile.
- ONNX and ONNX Runtime only when the student exports to RUA's adapter.
- ORA, read-only reference. Apache-2.0. Keep its notice if you copy code.

## References

- RUA simulator contract: `docs/simulators.md`.
- RUA MuJoCo fixture: `examples/mujoco_sim/`.
- RUA ONNX policy: `docs/hardware.md` and `server-core/src/so101/policy.rs`.
- ORA code mode: `ora/agent/code_mode/` and the ORA v0.1 blog post.
