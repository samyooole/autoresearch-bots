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
| Student | This repo, exported | ONNX policy that runs at 50 Hz in RUA |

## Current skeleton

The walking skeleton runs end to end. The RUA station starts with a local
SO-101 profile, the MuJoCo plant supplies the arm, the ball and the cameras,
the teacher sends one pose target, and the scorer writes one episode record.
A stationary ball at `(0.2, 0, 0.03)` is met within the 3 cm success distance.

Setup and run:

```sh
uv sync
./scripts/run_episode.sh
```

Useful environment variables:

```sh
BALL_START=0.2,0,0.03 BALL_VELOCITY=0,0,0 TEACHER_SPEED=0.15 ./scripts/run_episode.sh
```

The script reads the RUA checkout from `RUA_ROOT`, which defaults to `../rua`.
It writes the station, plant and teacher logs, and `episode.json`, to a short
`/tmp/ar-ep-*` directory. The short path keeps the Unix socket path under the
macOS limit.

Known limits of this skeleton:

- The teacher reads ground-truth ball state from `ball_state.json`. Camera
  perception is not connected yet.
- The ball is on the floor and does not move. A rolling ball is the next step.
- The local profile turns off the self-collision guard. RUA reports the folded
  rest pose as a shoulder-to-gripper collision. Turn the guard back on before
  any hardware work.
- The teacher sends one pose target and waits. It does not update the target
  while the arm moves.

To find a reachable target, run `./scripts/probe.sh`. It starts the station and
plant, then prints a reachability grid for previews. No motion occurs.

## Next steps

1. Close the loop for a rolling ball. A single target is stale by the time the
   arm arrives. A slow rolling ball already misses by about 5 cm. Use a timed
   action sequence with waypoints, or a short feedback loop that updates the
   intercept.
2. Replace the ground-truth ball state with camera perception. The plant
   already serves an overview frame and a wrist frame.
3. Add the sandboxed LLM teacher. Keep the same station path and the same
   scorer.
4. Add the negative control. A fixed pick-and-place shows whether code alone is
   enough.
5. Turn the self-collision guard back on and validate the pose before any
   hardware work.

## The loop

1. The LLM writes a teacher program against a small robot API.
2. The program runs in a sandbox and controls the simulated arm through the
   RUA station.
3. The frozen scorer measures the episode.
4. The loop keeps the best programs and the traces.
5. The best programs generate rollouts with randomized conditions.
6. A student policy trains on the rollouts.
7. The student exports to ONNX and runs through RUA's policy adapter.
8. The student is scored on the same task.

The LLM is a teacher and a program search engine. It is never a real-time
controller.

## Why the student exists

A program that runs in Python is not automatically deployable at 50 Hz. The
student earns its place only if it is faster, more robust or easier to deploy
than the teacher program.

Milestone 1 uses RUA's existing ONNX contract. The model takes `goal` (1x21:
current tool pose and target pose) and `history` (1x150: ten frames of joint
position, velocity and previous action). It returns `action` (1x5) and runs at
50 Hz. See `server-core/src/so101/policy.rs`.

That contract sees poses and joints, not pixels. So milestone 1 distills the
reach primitive and keeps perception in code. Extending the observation is a
separate decision with its own adapter and metadata checks.

## First task: rolling-ball interception

The task is to meet a ball that rolls across a table.

Why this task:

- It needs feedback. The ball moves, so a fixed trajectory fails.
- The scorer is automatic and cheap.
- The setup is safe. There is no person in the workspace.
- It extends to catching, which is a harder follow-up.
- It is the handshake problem without the human.

Scene:

- One SO-101 arm on a table.
- A ball with randomized speed, direction and start position.
- An overview camera and a wrist camera.
- Randomized camera latency and actuator delay.

Teacher program:

1. Read the latest camera frame and joint state.
2. Detect the ball and estimate its velocity.
3. Predict the intercept point.
4. Send pose targets through the station.
5. Close the gripper at contact.

Student input and output for milestone 1:

- Input: current tool pose, target pose and joint history.
- Output: five joint actions at 50 Hz.
- Perception stays in the teacher. The student learns the reach and the timing.

Scorer:

- Success when the tool center is within 2 cm of the ball center.
- Record time to contact, peak speed, trip events and joint-limit events.
- Fail on a protective stop or a lost ball.

## Constraints

1. Keep the ONNX contract fixed for milestone 1. A new observation contract is
   a separate milestone.
2. Freeze the scorer before the first teacher run. The teacher loop must not
   read or edit it.
3. Use a bounded task family for training. The LLM can propose variants, but the
   student trains on a fixed distribution.
4. Require a closed-loop teacher. An open-loop plan turns the student into a
   tape recorder.
5. Measure the teacher in Python at 50 Hz before training. If the program holds
   the rate and succeeds, report that the policy was not needed.

## Repository layout

```text
autoresearch-bots/
  pyproject.toml
  README.md
  scene/        MuJoCo model, ball, table, cameras
  plant/        Plant adapter, or a pinned copy of RUA's MuJoCo fixture
  teacher/      Sandbox, prompts, program runner, trace format
  scorer/       Frozen metrics, seeds, episode record
  train/        Rollout collection, BC or DAgger, ONNX export
  deploy/       RUA profile, policy settings, launch scripts
  artifacts/    Ignored: rollouts, checkpoints, plots
```

Keep the large artifacts out of Git. Keep the scorer in its own package with a
version string. Record the version with every episode.

## Phases

| Phase | Work | Deliverable | Exit condition |
| --- | --- | --- | --- |
| 0 | Task spec and frozen scorer | A number per episode | The scorer reproduces a fixed seed |
| 1 | Hand-written teacher | A working baseline | The arm meets the ball in simulation |
| 2 | Code-mode teacher | LLM programs and traces | The teacher improves over iterations |
| 3 | Distillation | ONNX policy | The student tracks the teacher within the target gap |
| 4 | Deployment | Policy profile in RUA | The student runs at 50 Hz with no trip |
| 5 | Negative control | Fixed pick-and-place | The report states whether code was enough |

## Experiments

E1. Teacher quality. Compare a hand-written controller, an LLM code-mode
controller and a scripted oracle with ground truth.

E2. Distillation. Compare behavior cloning and DAgger. Vary the rollout count.

E3. Deployment. Compare three runners on the same task:

1. The teacher program in Python.
2. The teacher program ported to the controller.
3. The ONNX student.

Measure success, latency, jitter and tracking error.

E4. Negative control. Use a slow, fixed pick-and-place. If the student does not
beat the teacher, record that result.

E5. Generalization. Test unseen ball speeds, directions and camera latency.

## What success looks like

- The teacher score improves across iterations.
- The student tracks the teacher within a stated gap.
- The student runs at 50 Hz with lower jitter than the Python teacher.
- The report includes one honest negative result.

A policy that only copies a slow program is not a success. A report that says
code was enough is a valid outcome.

## Risks

- The simulation-to-hardware gap. Motor delay, friction and camera noise differ.
- A brittle teacher. The student inherits the teacher's failures.
- A narrow ONNX contract. The student cannot learn perception in milestone 1.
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

1. Keep the pose-only ONNX contract or extend the observation.
2. Reuse `examples/mujoco_sim` directly or vendor a pinned copy.
3. Run the teacher in a subprocess sandbox or in process with a timeout.
4. Choose the first hardware milestone and the safety protocol.
5. Choose the student architecture and the export path.

## Dependencies

- RUA, pinned by version or git SHA. MIT license.
- MuJoCo, pinned. The RUA fixture uses version 4.0.1.
- NumPy, SciPy, PyTorch, ONNX and ONNX Runtime, pinned in the lockfile.
- ORA, read-only reference. Apache-2.0. Keep its notice if you copy code.

## References

- RUA simulator contract: `docs/simulators.md`.
- RUA MuJoCo fixture: `examples/mujoco_sim/`.
- RUA ONNX policy: `docs/hardware.md` and `server-core/src/so101/policy.rs`.
- ORA code mode: `ora/agent/code_mode/` and the ORA v0.1 blog post.
