"""Compare the camera estimate with the plant's ground truth."""

from rua_teacher import Robot

with Robot() as robot:
    task = robot.task()
    estimate = robot.estimate()
    truth = robot.ball()
    print("task", task)
    print("estimate", estimate)
    print("truth", {key: truth.get(key) for key in ("ball_position_m", "ball_velocity_m_s")})
