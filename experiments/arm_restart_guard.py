"""Read-only restart preflight. Never sends a robot command or unlocks teleop."""
import time

import rclpy
from std_srvs.srv import Trigger


def verify(node):
    client = node.create_client(Trigger, '/franka_teleop/right/restart_ready')
    if not client.wait_for_service(timeout_sec=5.0):
        raise RuntimeError('Restart interlock unavailable; relaunch teleop with the updated code.')
    future = client.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
    if not future.done() or future.result() is None or not future.result().success:
        raise RuntimeError('Teleop has not locked arm commands. Use r in the keyboard controls.')
    # The locked node removes its publisher. Verify absence, not DDS node names:
    # names may legitimately be UNKNOWN while endpoint discovery still works.
    # Allow removal to propagate; also fail closed for the older lock protocol.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    publishers = node.get_publishers_info_by_topic('/right/arm/end_effector_pose_cmd')
    if publishers:
        raise RuntimeError(
            f'{len(publishers)} arm command publisher(s) remain. Relaunch teleop once '
            'to load the updated restart interlock, and stop any other arm command producer.')
    if node.get_publishers_info_by_topic('/left/arm/end_effector_pose_cmd'):
        raise RuntimeError('Left-arm command publisher present; this restart is for the right arm only.')
    # Ensure the lock did not change while waiting for graph discovery.
    future = client.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
    if not future.done() or future.result() is None or not future.result().success:
        raise RuntimeError('Restart lock changed during preflight; restart refused.')


def main():
    rclpy.init()
    node = rclpy.create_node('arm_restart_preflight')
    try:
        verify(node)
        print('Verified: teleop is restart-locked and no arm command publishers remain.', flush=True)
    except Exception as exc:
        print(f'Restart refused: {exc}', flush=True)
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
