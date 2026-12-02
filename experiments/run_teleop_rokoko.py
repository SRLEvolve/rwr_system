#!/usr/bin/env python3

import numpy as np
import time
import json
from pathlib import Path
from copy import deepcopy

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import Point, TransformStamped, Vector3, Quaternion, PoseStamped
from tf2_ros import TransformBroadcaster

from scipy.spatial.transform import Rotation
from std_srvs.srv import Trigger, SetBool
from faive_system.src.common.transformation_utils import rigid_transform, complete_rotation_matrix
from faive_system.src.common.enums import TeleopState, HandChirality

class RokokoCoilDemo(Node):
    _restart_locked = False
    _home_motion = None

    def __init__(self, chirality=HandChirality.RIGHT):
        super().__init__(f"{chirality}_rokoko_coil_demo")
        self.declare_parameter("enable_left", False)      # global parameter for cross embodiment
        self.declare_parameter("enable_right", True)      # global parameter for cross embodiment
        self.declare_parameter("rokoko_source_frame_name", "wrist")      # global parameter for cross embodiment
        # interactive=False keeps the node purely service driven: no stdin prompts, so another
        # node (e.g. the HIL policy node) can own the terminal and call pause/resume itself.
        self.declare_parameter("interactive", True)
        # Rotation of the hand's TRANSLATION about the world z (up) axis, applied to the position change
        # only (wrist rotations are untouched). 0 = upstream behaviour. 180 if the arm moves mirrored in
        # x/y (forward/back + left/right) while up/down and all wrist rotations are correct.
        self.declare_parameter("coil_yaw_deg", 0.0)
        # Components of the wrist's rotation change (about world axes) to invert before applying it to the
        # arm: comma-separated "roll" (x), "pitch" (y), "yaw" (z). "" or "none" = upstream behaviour.
        # "pitch" if bending the wrist up makes the arm's wrist go down while yaw and roll are correct.
        # (Names, not x/y/z: ROS/YAML would read a bare "y" as the boolean true.)
        self.declare_parameter("rotation_flip_axes", "")

        self.enable_left = self.get_parameter("enable_left").value
        self.enable_right = self.get_parameter("enable_right").value
        self.rokoko_source_frame_name = self.get_parameter("rokoko_source_frame_name").value
        self.interactive = self.get_parameter("interactive").value

        enabled = False
        if chirality=="left" and self.enable_left:
            enabled = True
        elif chirality=="right" and self.enable_right:
            enabled = True
        self.enabled = enabled
        if not enabled:
            return

        self.X_bCP_G = None  # rigid_transform from coil pro to glove wrist
        self.X_bCP_G_init = (
            None  # Initial rigid_transform from coil pro to glove wrist
        )

        self.X_W_bCP = rigid_transform( # from Coil pro in world frame. Translation doesn't matter
            [0.5, 0.0, 0.0],
            [0.7071, 0.0, 0.0, 0.7071]
        )
        coil_yaw_deg = float(self.get_parameter("coil_yaw_deg").value)
        self._R_translation_yaw = Rotation.from_euler("z", coil_yaw_deg, degrees=True).as_matrix()
        flip_axes = {t.strip() for t in str(self.get_parameter("rotation_flip_axes").value).lower().split(",")} - {"", "none"}
        unknown = flip_axes - {"roll", "pitch", "yaw"}
        if unknown:
            raise ValueError(f"rotation_flip_axes: unknown {sorted(unknown)}, use roll/pitch/yaw")
        self._rotation_flip = np.array([-1.0 if n in flip_axes else 1.0 for n in ("roll", "pitch", "yaw")])
        if flip_axes:
            self.get_logger().info(f"Wrist rotation change inverted for: {', '.join(sorted(flip_axes))}")
        if coil_yaw_deg != 0.0:
            self.get_logger().info(f"Hand translation rotated by {coil_yaw_deg:.0f} deg about world z (rotations unchanged)")

        self.chirality = chirality
        self._home_path = Path.home() / '.config' / 'rwr' / f'arm_home_{chirality}.json'
        self._home_pose = None
        if self._home_path.exists():
            try:
                home = json.loads(self._home_path.read_text())
                pos = np.asarray(home['position'], dtype=float)
                quat = np.asarray(home['quaternion_xyzw'], dtype=float)
                if pos.shape != (3,) or quat.shape != (4,) or not np.all(np.isfinite(np.r_[pos, quat])) or np.linalg.norm(quat) < 1e-6:
                    raise ValueError('Invalid home pose')
                self._home_pose = rigid_transform(pos, Rotation.from_quat(quat).as_quat())
            except (ValueError, KeyError, OSError) as exc:
                self.get_logger().error(f'Cannot load home pose: {exc}')

        self.X_W_fEE_d = None
        self.X_W_fEE_init = None
        self.X_W_fEE = None
        self._arm_pose_received_at = None
        self._glove_pose_received_at = None

        self.rokoko_pose_sub = self.create_subscription(
            PoseStamped, f"/ingress/{self.chirality}/{self.rokoko_source_frame_name}", self.rokoko_pose_callback, 10
        )

        # publishes to arm/end_effector_pose_cmd
        self.arm_publisher = self.create_publisher(
            PoseStamped, f"/{self.chirality}/arm/end_effector_pose_cmd", 10
        )

        self.tf_publisher = TransformBroadcaster(self)

        self.arm_subscriber = self.create_subscription(
            PoseStamped, f"/{self.chirality}/arm/end_effector_pose", self.arm_pose_callback, 10
        )

        # the teleop is modeled as a state machine
        # 0: unready
        # 1: paused
        # 2: running
        # Transition from unready to paused is to move the robot to default position
        # Transition from paused to running requires the calibration of the hand
        self._state = TeleopState.UNREADY
        self.DT = 0.02
        self.timer = self.create_timer(self.DT, self.main_loop_cb)

        # Create Pause and Resume services
        self.move2init_service = self.create_service(
            Trigger, 
            f"/franka_teleop/{self.chirality}/move2init",   # service name
            self.move2init_callback
        )
        self.pause_service = self.create_service(
            Trigger, 
            f"/franka_teleop/{self.chirality}/pause",   # service name
            self.pause_callback
        )
        self.resume_service = self.create_service(
            Trigger,
            f"/franka_teleop/{self.chirality}/resume",  # service name
            self.resume_callback
        )
        self.restart_lock_service = self.create_service(
            SetBool, f"/franka_teleop/{self.chirality}/restart_lock", self.restart_lock_callback
        )
        self.restart_ready_service = self.create_service(
            Trigger, f"/franka_teleop/{self.chirality}/restart_ready", self.restart_ready_callback
        )
        self.home_service = self.create_service(
            Trigger, f"/franka_teleop/{self.chirality}/home", self.home_callback)
        self.save_home_service = self.create_service(
            Trigger, f"/franka_teleop/{self.chirality}/save_home", self.save_home_callback)

        self._calc_translation_func = self.calc_translation_ScaledPosMapping
        # self._calc_translation_func = self.calc_translation_ClampV
        # self._calc_translation_func = self.calc_translation_VJoyStick

    def move2init_callback(self, request, response):
        if self._home_motion is not None:
            response.success = False
            response.message = "Home motion is active. Pause it before moving to init."
            return response
        if self._restart_locked:
            response.success = False
            response.message = "Arm restart is locked; motion commands are disabled."
            return response
        if self._state == TeleopState.UNREADY: 
            response.success = False
            response.message = f"Waiting for robot pose on /{self.chirality}/arm/end_effector_pose. Check the NUC arm controller and ROS domain."
            return response
        if self._state == TeleopState.RUNNING: 
            response.success = False
            response.message = "Cannot move to init pose while teleop is running. Pause first."
            return response
        
        if self.chirality == HandChirality.LEFT:
            start_target_pos = np.array([0.40, 0.36, 0.2])
            start_target_rot = complete_rotation_matrix(x=[1, 0, 0], z=[0, 0, -1])
        else:
            start_target_pos = np.array([0.45, -0.36, 0.2])
            start_target_rot = complete_rotation_matrix(x=[1, 0, 0], z=[0, 0, -1])

        start_target = rigid_transform(start_target_pos, Rotation.from_matrix(start_target_rot).as_quat())
        self.publish_target_pose(start_target)
        self.X_W_fEE_init = deepcopy(start_target)
        self.Xr_W_fEE_init = np.eye(4)
        self.Xr_W_fEE_init[:3,:3] = self.X_W_fEE_init[:3,:3]
        self.Xt_W_fEE_init = rigid_transform(self.X_W_fEE_init[:3,3], [0,0,0,1])

        response.success = True
        return response
    
    def pause_callback(self, request, response):
        if self._home_motion is not None:
            self._home_motion = None
            if not self._restart_locked and self._arm_pose_received_at is not None and time.monotonic() - self._arm_pose_received_at < 1.0:
                self.publish_target_pose(self.X_W_fEE)
        if self._state == TeleopState.UNREADY:
            # No commands can be published in UNREADY, so pausing is already
            # satisfied. Remain UNREADY until arm feedback arrives.
            response.success = True
            response.message = "Teleop is inactive: still waiting for robot pose."
            return response
        self._state = TeleopState.PAUSED
        response.success = True
        return response

    def resume_callback(self, request, response):
        if self._home_motion is not None:
            response.success = False
            response.message = "Home motion is active. Enter cancels it; press Enter again to resume."
            return response
        if self._restart_locked:
            response.success = False
            response.message = "Arm restart is locked. Press r to retry the restart."
            return response
        if self._state == TeleopState.UNREADY:
            response.success = False
            response.message = f"Cannot resume: no robot pose received on /{self.chirality}/arm/end_effector_pose. Check the NUC arm controller and ROS domain."
            self.get_logger().warn(response.message)
            return response

        now = time.monotonic()
        if self._arm_pose_received_at is None or now - self._arm_pose_received_at > 1.0:
            response.success = False
            response.message = "Cannot resume: arm feedback is stale. Wait for the controller or press r to restart."
            return response
        if self._glove_pose_received_at is None or now - self._glove_pose_received_at > 1.0:
            response.success = False
            response.message = "Cannot resume: glove feedback is stale. Check Rokoko streaming."
            return response

        if self.get_hand_pose() is None:
            # Resuming without a glove pose cannot be calibrated. Refuse instead of raising,
            # so a caller driving this service (HIL takeover) just stays paused.
            self.get_logger().warn("Cannot resume: no glove pose received yet")
            response.success = False
            response.message = f"Cannot resume: no glove pose received on /ingress/{self.chirality}/{self.rokoko_source_frame_name}. Check Rokoko streaming."
            return response

        self.init_glove_pose()
        self._state = TeleopState.RUNNING
        response.success = True
        return response

    def restart_lock_callback(self, request, response):
        # Services, subscriptions and the timer share the default mutually-exclusive
        # callback group: acknowledgement means no target publish is still in flight.
        # Removing the DDS endpoint makes the interlock independently verifiable
        # even when discovery reports _NODE_NAME_UNKNOWN_ for a publisher.
        self._home_motion = None
        if request.data:
            self._restart_locked = True
            if self.arm_publisher is not None:
                if not self.destroy_publisher(self.arm_publisher):
                    response.success = False
                    response.message = "Could not remove arm command publisher; restart refused."
                    return response
                self.arm_publisher = None
        elif self.arm_publisher is None:
            self.arm_publisher = self.create_publisher(
                PoseStamped, f"/{self.chirality}/arm/end_effector_pose_cmd", 10
            )
        self._state = TeleopState.UNREADY
        self.X_W_fEE = self.X_W_fEE_init = self.X_W_fEE_d = None
        self.X_bCP_G = self.X_bCP_G_init = None
        self._arm_pose_received_at = self._glove_pose_received_at = None
        self._restart_locked = bool(request.data)
        response.success = True
        response.message = ("Arm commands locked for restart." if request.data else
                            "Restart complete. Waiting for fresh poses; press Enter to resume.")
        return response

    def restart_ready_callback(self, request, response):
        response.success = (self._restart_locked and self._state != TeleopState.RUNNING
                            and self.arm_publisher is None)
        response.message = self.get_fully_qualified_name()
        return response

    def _home_allowed(self, response):
        if self._restart_locked or self._state != TeleopState.PAUSED or self._home_motion is not None:
            response.message = "Pause teleop and finish/cancel any home motion first; restart lock must be released."
        elif self.X_W_fEE is None or self._arm_pose_received_at is None or time.monotonic() - self._arm_pose_received_at > 1.0:
            response.message = "Fresh arm feedback is required for home."
        else:
            return True
        response.success = False
        return False

    def save_home_callback(self, request, response):
        if not self._home_allowed(response):
            return response
        pose = deepcopy(self.X_W_fEE)
        home = {'position': pose[:3, 3].tolist(),
                'quaternion_xyzw': Rotation.from_matrix(pose[:3, :3]).as_quat().tolist()}
        try:
            self._home_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._home_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(home, indent=2) + '\n')
            temporary.replace(self._home_path)
        except OSError as exc:
            response.success = False
            response.message = f'Could not save home: {exc}'
            return response
        self._home_pose = pose
        response.success = True
        response.message = f'Current arm pose saved as home in {self._home_path}. No motion commanded.'
        return response

    def home_callback(self, request, response):
        if not self._home_allowed(response):
            return response
        if self._home_pose is None:
            response.success = False
            response.message = 'No saved home. Press H to save the current pose.'
            return response
        start = deepcopy(self.X_W_fEE)
        goal = deepcopy(self._home_pose)
        delta = Rotation.from_matrix(goal[:3, :3] @ start[:3, :3].T).as_rotvec()
        # Quintic easing has peak slope 1.875. Bound Cartesian target speed to
        # 5 cm/s and angular target speed to 0.3 rad/s with zero endpoint velocity.
        duration = max(2.0, 1.875 * np.linalg.norm(goal[:3, 3] - start[:3, 3]) / .05,
                       1.875 * np.linalg.norm(delta) / .3)
        self._home_motion = dict(start=start, goal=goal, delta=delta, duration=duration,
                                 started=time.monotonic(), previous=start)
        response.success = True
        response.message = f'Moving home over {duration:.1f}s; keep the path clear. Teleop stays paused. Enter cancels.'
        return response

    def _step_home(self):
        motion = self._home_motion
        now = time.monotonic()
        if self._arm_pose_received_at is None or now - self._arm_pose_received_at > 1.0:
            self._home_motion = None
            self.get_logger().error('Home motion stopped: arm feedback is stale.')
            return
        position_error = np.linalg.norm(motion['previous'][:3, 3] - self.X_W_fEE[:3, 3])
        angle_error = Rotation.from_matrix(motion['previous'][:3, :3] @ self.X_W_fEE[:3, :3].T).magnitude()
        elapsed = now - motion['started']
        if position_error > .08 or angle_error > .5 or elapsed > motion['duration'] + 10:
            self._home_motion = None
            self.publish_target_pose(self.X_W_fEE)
            self.get_logger().error('Home motion stopped: arm did not track the target. Teleop remains paused.')
            return
        u = min(1.0, max(0.0, elapsed / motion['duration']))
        blend = 10*u**3 - 15*u**4 + 6*u**5
        target = np.eye(4)
        target[:3, 3] = motion['start'][:3, 3] + blend * (motion['goal'][:3, 3] - motion['start'][:3, 3])
        target[:3, :3] = Rotation.from_rotvec(blend * motion['delta']).as_matrix() @ motion['start'][:3, :3]
        self.publish_target_pose(target)
        motion['previous'] = target
        if u >= 1 and np.linalg.norm(target[:3, 3] - self.X_W_fEE[:3, 3]) < .01 and Rotation.from_matrix(target[:3, :3] @ self.X_W_fEE[:3, :3].T).magnitude() < .05:
            self._home_motion = None
            self.get_logger().info('Home reached. Teleop remains paused; Enter resumes.')

    def arm_pose_callback(self, msg: PoseStamped):
        if self._restart_locked:
            return
        self._arm_pose_received_at = time.monotonic()
        orientation = msg.pose.orientation
        position = msg.pose.position
        # Get the pose of the wrist
        self.X_W_fEE = rigid_transform(
            [position.x, position.y, position.z],
            [orientation.x, orientation.y, orientation.z, orientation.w],
        )

    def rokoko_pose_callback(self, msg: PoseStamped):
        if self._restart_locked:
            return
        self._glove_pose_received_at = time.monotonic()
        orientation = msg.pose.orientation
        position = msg.pose.position
        # Get the pose of the wrist
        self.X_bCP_G = rigid_transform(
            [position.x, position.y, position.z],
            [orientation.x, orientation.y, orientation.z, orientation.w],
        )

        if self.X_W_fEE_init is not None:
            self.publish_tf(f"{self.chirality}_robot_init", self.X_W_fEE_init, f"{self.chirality}_panda_link0")

        self.publish_tf(f"{self.chirality}_coil_pro", self.X_W_bCP, f"{self.chirality}_panda_link0")
        if self.X_bCP_G_init is not None:
            self.publish_tf(f"{self.chirality}_glove_init", self.X_bCP_G_init, "coil_pro")
        self.publish_tf(f"{self.chirality}_glove_wrist", self.X_bCP_G, "coil_pro")

    def get_hand_pose(self):
        return deepcopy(self.X_bCP_G)

    def main_loop_cb(self):
        """
        Main loop for the rokoko_coil_demo node. Modeled as a state machine
        """
        if self._restart_locked:
            return
        if self._home_motion is not None:
            self._step_home()
            return
        if self._state == TeleopState.UNREADY: # waiting robot pose
            self.X_W_fEE_init = deepcopy(self.X_W_fEE)
            if self.X_W_fEE_init is not None:
                self.Xr_W_fEE_init = np.eye(4)
                self.Xr_W_fEE_init[:3,:3] = self.X_W_fEE_init[:3,:3]
                self.Xt_W_fEE_init = rigid_transform(self.X_W_fEE_init[:3,3], [0,0,0,1])
                self._state = TeleopState.PAUSED
        elif self._state == TeleopState.PAUSED: # paused
            pass
        elif self._state == TeleopState.RUNNING:
            X_W_fEE_d = self.compute_robot_target()
            self.publish_target_pose(X_W_fEE_d)


    def compute_robot_target(self):
        if self.X_bCP_G_init is None or self.X_W_fEE_init is None:
            self.get_logger().warn("Initial poses not set yet")
            return self.X_W_fEE

        # Compute the pose of the glove in world frame
        X_W_G = self.X_W_bCP @ self.X_bCP_G
        Xr_W_G = np.eye(4)
        Xr_W_G[:3,:3] = X_W_G[:3,:3]

        Xt_W_fEE_d = self._calc_translation_func(X_W_G)
        # Compute the target pose for the robot: the glove's rotation change since init (in world frame)
        # applied to the arm's initial orientation. Same as Xr_W_G @ inv(Xr_W_G_init) @ Xr_W_fEE_init,
        # with optional per-axis inversion of the change (rotation_flip_axes).
        dR_W = X_W_G[:3,:3] @ self.Xr_W_G_init[:3,:3].T
        if np.any(self._rotation_flip < 0):
            dR_W = Rotation.from_rotvec(Rotation.from_matrix(dR_W).as_rotvec() * self._rotation_flip).as_matrix()
        Xr_W_fEE_d = np.eye(4)
        Xr_W_fEE_d[:3,:3] = dR_W @ self.Xr_W_fEE_init[:3,:3]
        X_W_fEE_d = Xt_W_fEE_d @ Xr_W_fEE_d

        return X_W_fEE_d

    def publish_target_pose(self, X_W_fEE_d):
        if self._restart_locked:
            return
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        x, y, z = X_W_fEE_d[:3, 3]
        msg.pose.position = Point(x=x, y=y, z=z)
        quat = Rotation.from_matrix(X_W_fEE_d[:3,:3]).as_quat()# x, y, z, w
        msg.pose.orientation = Quaternion(
            x=quat[0], y=quat[1], z=quat[2], w=quat[3]
        )
        self.arm_publisher.publish(msg)

    def init_glove_pose(self):

        self.X_W_fEE_init = deepcopy(self.X_W_fEE)
        if self.X_W_fEE_init is not None:
            self.Xr_W_fEE_init = np.eye(4)
            self.Xr_W_fEE_init[:3,:3] = self.X_W_fEE_init[:3,:3]
            self.Xt_W_fEE_init = rigid_transform(self.X_W_fEE_init[:3,3], [0,0,0,1])

        self.X_bCP_G_init = self.get_hand_pose()
        self.Xr_bCP_G_init = np.eye(4)
        self.Xr_bCP_G_init[:3,:3] = self.X_bCP_G_init[:3,:3]
        
        self.X_W_G_init = self.X_W_bCP @ self.X_bCP_G_init

        self.Xr_W_G_init = np.eye(4)
        self.Xr_W_G_init[:3,:3] = self.X_W_G_init[:3,:3]
        
        self.Xt_W_G_init = rigid_transform(self.X_W_G_init[:3,3], [0,0,0,1])
        self.Xr_W_G_init_inv = np.linalg.inv(self.Xr_W_G_init)

        self.Xr_W_G_init_fEE_init = np.linalg.inv(self.Xr_W_G_init) @ self.Xr_W_fEE_init

        self.get_logger().info("Calibration complete")

        
    def publish_tf(self, frame_id, X, parent_frame_id):
        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = parent_frame_id
        msg.child_frame_id = frame_id
        msg.transform.translation = Vector3(
            x=X[0,3], y=X[1,3], z=X[2,3]
        )
        quat = Rotation.from_matrix(X[:3,:3]).as_quat() # x, y, z, w
        msg.transform.rotation = Quaternion(
            x=quat[0], y=quat[1], z=quat[2], w=quat[3]
        )
        self.tf_publisher.sendTransform(msg)


    ### Implementations of different ways to calculate the translation cmd
    def calc_translation_VJoyStick(self, X_W_G):
        """
        assume the glove is a virtual joystick. Translate the position difference into velocity
        """
        if not hasattr(self, "_vjoy_gain"):
            self._vjoy_gain = 5.0
        if not hasattr(self, "_vjoy_deadzone"):
            self._vjoy_deadzone = 0.05
        
        t_W_G_delta = X_W_G[:3,3] - self.Xt_W_G_init[:3,3]
        if np.linalg.norm(t_W_G_delta) < self._vjoy_deadzone:
            t_W_G_delta *= 0
        t_W_G_delta *= self._vjoy_gain
        Xt_W_fEE_d = rigid_transform(t_W_G_delta* self.DT + self.X_W_fEE[:3,3],[0,0,0,1])
        return Xt_W_fEE_d

    ### Implementations of different ways to calculate the translation cmd
    def calc_translation_ClampV(self, X_W_G):
        """
        Calculate the difference between the previous step, clamp the velocity
        """
        if not hasattr(self, "_pdiff_max"):
            self._pdiff_max = 0.01
        if not hasattr(self, "X_W_G_prev"):
            self.X_W_G_prev = deepcopy(X_W_G)

        t_W_G_delta = X_W_G[:3,3] - self.X_W_G_prev[:3,3]
        self.X_W_G_prev = deepcopy(X_W_G)
        # print(np.linalg.norm(t_W_G_delta))
        # clamp the diff
        if np.linalg.norm(t_W_G_delta) > self._pdiff_max:
            t_W_G_delta = self._pdiff_max * t_W_G_delta / np.linalg.norm(t_W_G_delta)

        Xt_W_fEE_d = rigid_transform(t_W_G_delta + self.X_W_fEE[:3,3],[0,0,0,1])
        return Xt_W_fEE_d

    def calc_translation_ScaledPosMapping(self, X_W_G):
        """
        The robot follows the difference in the position of the glove, but the velocity is clamped
        """
        if not hasattr(self, "_pos_mapping_scale"):
            self._pos_mapping_scale = 1.0

        Xt_W_G_delta = np.linalg.inv(self.Xt_W_G_init) @ rigid_transform(
            X_W_G[:3,3],
            [0,0,0,1]
        )
        Xt_W_G_delta[:3,3] *= self._pos_mapping_scale
        Xt_W_G_delta[:3,3] = self._R_translation_yaw @ Xt_W_G_delta[:3,3]
        Xt_W_fEE_d =  Xt_W_G_delta @ self.Xt_W_fEE_init
        return Xt_W_fEE_d


def main(args=None):
    rclpy.init(args=args)
    nodes = [RokokoCoilDemo(chirality=side) for side in HandChirality]
    active_nodes = []
    for node in nodes:
        if node.enabled:
            active_nodes.append(node)
        else:
            node.destroy_node()
    if not active_nodes:
        rclpy.shutdown()
        return

    import threading

    executor = rclpy.executors.MultiThreadedExecutor()
    for node in active_nodes:
        executor.add_node(node)

    def spin():
        try:
            executor.spin()
        except (ExternalShutdownException, KeyboardInterrupt):
            pass

    spin_thread = threading.Thread(target=spin, daemon=True)
    spin_thread.start()

    interactive = any(node.interactive for node in active_nodes)
    if not interactive:
        # Service driven mode (HIL): the robot is initialized by whoever owns it, and
        # pause/resume come from /franka_teleop/<chirality>/{pause,resume}. Just serve.
        print("Teleop running in non-interactive mode, waiting for pause/resume service calls")
        try:
            spin_thread.join()
        except KeyboardInterrupt:
            pass
        executor.shutdown()
        for node in active_nodes:
            node.destroy_node()
        rclpy.try_shutdown()
        return

    for node in active_nodes:
        while rclpy.ok() and node.X_W_fEE is None:
            print(f"Waiting for {node.chirality} robot pose...")
            time.sleep(1)

    input("Press enter to move the robot to init pose")
    for node in active_nodes:
        node.move2init_callback(Trigger.Request(), Trigger.Response())

    input("Press enter to calibrate the gloves")
    for rcd in active_nodes:
        while rcd.get_hand_pose() is None:
            print(f"Waiting for {rcd.chirality} glove pose...")
            time.sleep(0.2)
        result = rcd.resume_callback(Trigger.Request(), Trigger.Response())

    keep_running = True
    try:
        while keep_running:
            input("Press enter to pause")

            for rcd in active_nodes:
                rcd.pause_callback(Trigger.Request(), Trigger.Response())

            input("Press enter to resume to accurate mode")
            for rcd in active_nodes:
                # # use the v joy stick
                # rcd._calc_translation_func = rcd.calc_translation_VJoyStick
        

                # use the pose scale
                rcd._calc_translation_func = rcd.calc_translation_ScaledPosMapping 
                rcd._pos_mapping_scale = 0.6
        
            for rcd in active_nodes:
                rcd.resume_callback(Trigger.Request(), Trigger.Response())

            input("Press enter to pause")
            for rcd in active_nodes:
                rcd.pause_callback(Trigger.Request(), Trigger.Response())

            input("Press enter to resume to normal mode")
            for rcd in active_nodes:
                rcd._calc_translation_func = rcd.calc_translation_ScaledPosMapping
                rcd._pos_mapping_scale = 1.0

            for rcd in active_nodes:
                rcd.resume_callback(Trigger.Request(), Trigger.Response())


    except KeyboardInterrupt:
        keep_running = False

    executor.shutdown()
    spin_thread.join()
    for node in active_nodes:
        node.destroy_node()
    rclpy.try_shutdown()

if __name__ == "__main__":
    main()
