"""Capture one overview frame and print the ground-truth ball state."""

from rua_teacher import Robot

with Robot() as robot:
    jpeg = robot.camera("sim_overview")
    path = robot.episode_directory / "overview.jpg"
    path.write_bytes(jpeg)
    print("saved", path, "bytes", len(jpeg))
    print("ball", robot.ball())
