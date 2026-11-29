"""DeepSeek teacher for the hidden-mass push task with a minimal prompt.

The prompt states the hidden mass but gives no probe recipe. The model wrote a
feedback loop: push, measure the block move, update a gain estimate, repeat.
Attempt 0 passed all three episodes at a 0.46 cm mean.

"""

import numpy as np
from rua_teacher import Robot

def main():
    with Robot() as robot:
        scene = robot.scene()
        print("Initial scene:", scene)
        block = np.array(scene['block_position_m'])
        target = np.array(scene['target_m'])
        block_z = block[2]
        r_est = 0.0
        max_iter = 10

        for it in range(max_iter):
            scene = robot.scene()
            block = np.array(scene['block_position_m'])
            target = np.array(scene['target_m'])
            tool = np.array(scene['tool_position_m'])
            error = target - block
            error[2] = 0.0
            dist = np.linalg.norm(error)
            print(f"\nIter {it}: block={block}, target={target}, dist={dist:.4f}, r_est={r_est:.4f}")

            if dist < 0.012:
                print("Within tolerance, stopping.")
                break

            push_dir = error / dist
            desired_move = min(dist, 0.03)
            D_cmd = desired_move - r_est
            if D_cmd < 0.005:
                D_cmd = 0.005

            push_target = block + push_dir * (D_cmd - 0.02)
            push_target[2] = block_z

            staging = block - push_dir * 0.05
            staging[2] = block_z

            # preview staging
            pv = robot.preview(staging.tolist(), approach=None)
            print(f"  Staging {staging}, preview ok={pv['ok']}, reason={pv.get('reason','')}")
            if not pv['ok']:
                for off in [0.04, 0.03, 0.02, 0.01]:
                    staging = block - push_dir * off
                    staging[2] = block_z
                    pv = robot.preview(staging.tolist(), approach=None)
                    if pv['ok']:
                        print(f"  Using offset {off}")
                        break
                else:
                    print("  Cannot reach staging, aborting.")
                    break

            # safe move to staging if tool is on target side
            if np.dot(tool - block, push_dir) > 0:
                above = staging.copy()
                above[2] = block_z + 0.1
                print(f"  Safe move via above: {above}")
                robot.move(above.tolist(), speed=1.0)

            res = robot.move(staging.tolist(), at_seconds=0.0, speed=1.0)
            print(f"  Move to staging: {res}")

            # preview push_target
            pv2 = robot.preview(push_target.tolist(), approach=None)
            print(f"  Push target {push_target}, preview ok={pv2['ok']}, reason={pv2.get('reason','')}")
            if not pv2['ok']:
                for dm in [0.02, 0.015, 0.01, 0.005]:
                    push_target = block + push_dir * (dm - 0.02)
                    push_target[2] = block_z
                    pv2 = robot.preview(push_target.tolist(), approach=None)
                    if pv2['ok']:
                        print(f"  Using reduced D_cmd {dm}")
                        D_cmd = dm
                        break
                else:
                    print("  Cannot reach push target, aborting.")
                    break

            # perform push
            res = robot.move(push_target.tolist(), at_seconds=0.0, speed=1.0)
            print(f"  Push move: {res}")

            # measure result
            new_scene = robot.scene()
            new_block = np.array(new_scene['block_position_m'])
            actual_move = np.dot(new_block - block, push_dir)
            print(f"  Actual block move: {actual_move:.4f} (commanded D_cmd={D_cmd:.4f})")
            r_meas = actual_move - D_cmd
            r_est = 0.7 * r_est + 0.3 * r_meas
            print(f"  Updated r_est: {r_est:.4f}")

        # final verification
        scene = robot.scene()
        block = np.array(scene['block_position_m'])
        target = np.array(scene['target_m'])
        final_dist = np.linalg.norm((target - block)[:2])
        print(f"\nFinal block={block}, target={target}, dist={final_dist:.4f}")
        if final_dist < 0.015:
            print("SUCCESS")
        else:
            print("FAIL")

if __name__ == "__main__":
    main()
