#!/usr/bin/env python3
"""
Usage:
ros2 topic pub /model_inference_command std_msgs/msg/String "{data: 'stop'}"

This node is data-driven from the inference config yaml (see
experiments/cfgs/inference_config_*.yaml). The config declares:
  - camera_topics / camera_names   : the camera streams to subscribe to
  - observations                   : model obs key -> ros topic to read it from
  - actions                        : model action key -> {topic} (hardware destination)
Keys containing "arm" are treated as a 7-dim arm pose (PoseStamped:
position + quaternion); keys containing "hand" as a Float32MultiArray of
joint angles. Single- vs dual-arm is just how many entries the dicts have,
so the same node handles both unimanual and bimanual policies.
"""
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from std_msgs.msg import Float32MultiArray
from std_msgs.msg import String as ROSString
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from copy import deepcopy
from cv_bridge import CvBridge
from threading import Lock
from functools import partial
import cv2
from scipy.spatial.transform import Rotation

import torch
import yaml

from faive_system.src.common.ros_utils import numpy_to_float32_multiarray, float32_multiarray_to_numpy
from srl_il.export.policy import get_policy_from_ckpt
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy

import h5py
import json
import os
import re
import shutil
import socket
from datetime import datetime
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParametersAtomically
from std_srvs.srv import Trigger

class CameraListener(Node):
    def __init__(self, camera_topic, name, node):
        self.camera_topic = camera_topic
        self.lock = Lock()
        self.image = None
        self.image_stamp = None
        self.name = name
        self.im_subscriber = node.create_subscription(
            Image, self.camera_topic, self.recv_im,
            QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, durability=DurabilityPolicy.VOLATILE),
            callback_group=node.observation_callbacks,
        )

    def recv_im(self, msg: Image):
        with self.lock:
            self.image = msg
            self.image_stamp = msg.header.stamp

    def get_im(self):
        with self.lock:
            return deepcopy(self.image), self.image_stamp


class PolicyPlayerAgent(Node):
    @staticmethod
    def _is_arm_key(key):
        """Arm keys carry a 7-dim PoseStamped; hand keys a Float32MultiArray."""
        return "arm" in key

    def __init__(self):
        super().__init__("policy_publisher")

        # --- Declare and get parameters ---
        self.declare_parameter("policy_ckpt_path", "")   # assume the policy ckpt is saved with its config
        self.declare_parameter("hand_qpos_dim", 17)
        self.declare_parameter("preview", False)
        self.declare_parameter("allow_arm_init", False)
        self.declare_parameter("arm_init_pose", "")
        self.preview = self.get_parameter("preview").value
        self.allow_arm_init = self.get_parameter("allow_arm_init").value and not self.preview
        arm_init_pose = self.get_parameter("arm_init_pose").value
        self.arm_init_target = None
        self.hand_open_pose = None        # hand joints when the arm home was set (lab eval start: hand open)
        self.arm_init_release = False     # init_arm_release: open the hand (hand_open_pose) once the arm is there
        self.arm_init_release_t0 = None
        if self.allow_arm_init and arm_init_pose:
            target = np.asarray(yaml.safe_load(arm_init_pose), dtype=np.float64)
            if target.shape != (7,) or not np.isfinite(target).all() or not np.isclose(
                np.linalg.norm(target[3:]), 1.0, atol=0.001
            ):
                raise ValueError("arm_init_pose must be [x, y, z, qx, qy, qz, qw] with a unit quaternion")
            self.arm_init_target = target
        self.declare_parameter("logfile_root", "")      # root directory for logging
        # Deployment recording: drive the demo logger (logger_node.py) so every start..stop of the policy is
        # saved as one episode (all sensors, see cfgs/logger/deployment_right.yaml) and uploaded like the demos.
        self.declare_parameter("record_episodes", False)
        # model input images in the 10 Hz step log: "float" (as fed to the model), "uint8" (lossless: the model
        # gets uint8 pixels / 255, so value = stored / 255 exactly, 8x smaller) or "none"
        self.declare_parameter("log_images", "float")
        self.declare_parameter("episode_dir", "")         # logger dataset folder; step logs move next to episodes
        # Arm feedback is stamped on the arm PC; its clock may run ahead of this laptop's (measured ~27 ms).
        self.declare_parameter("max_clock_skew", 0.1)    # seconds of negative observation age tolerated
        self.declare_parameter("min_free_gb", 15.0)       # skip recording below this much free disk
        self.declare_parameter("task", "")
        # t2wm world-model students (t2wm.json next to the checkpoint, see t2wm_policy.py): which cube colour to sort
        # (changeable between runs with the command "colour:<red|blue|yellow>") and the frame (auto: from t2wm.json)
        self.declare_parameter("cube_colour", "red")
        self.declare_parameter("t2wm_frame", "auto")
        self.cube_colour = str(self.get_parameter("cube_colour").value).lower()

        self.declare_parameter("inference_cfg_file", "")
        self.policy_ckpt_path = self.get_parameter("policy_ckpt_path").value
        self.hand_qpos_dim = self.get_parameter("hand_qpos_dim").value
        self.logfile_root = self.get_parameter("logfile_root").value
        self.record_episodes = self.get_parameter("record_episodes").value
        self.log_images = str(self.get_parameter("log_images").value).lower()
        self.episode_dir = os.path.expanduser(self.get_parameter("episode_dir").value)
        self.min_free_gb = self.get_parameter("min_free_gb").value
        self.task = self.get_parameter("task").value
        self.episode_meta = None
        self.last_episode = None   # stem of the last saved episode (for "discard")
        # After "stop" a recorded run waits for the operator: "save" (upload) or "discard" (delete now).
        self.pending = None
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(ROSString, "/policy_inference/state", latched)
        if self.record_episodes:
            self.logger_clients = {
                name: self.create_client(Trigger, f"/demo_logger/{name}")
                for name in ("start_recording", "stop_recording", "save_recording",
                             "discard_recording", "delete_last_recording")
            }
            self.note_client = self.create_client(SetParametersAtomically, "/demo_logger/add_note")
            # Raw camera bags grow ~90 MB/s until the background save compresses them: stop recording
            # (never the policy) before the disk fills up.
            self.create_timer(2.0, self.check_disk_space)

        self.control_freq_hz = 10
        self.max_observation_age = 2.0 / self.control_freq_hz
        self.max_clock_skew = float(self.get_parameter("max_clock_skew").value)

        # --- Load the inference config (cameras / observation / action mapping) ---
        self.inference_cfg_file = self.get_parameter("inference_cfg_file").value
        if self.inference_cfg_file == "":
            raise RuntimeError("inference_cfg_file parameter is required")
        with open(self.inference_cfg_file, "r") as f:
            inference_config = yaml.safe_load(f)
        self.rgb_process_dict = inference_config.get("rgb_process_dict", {}) or {}
        self.resize_image_size = tuple(inference_config.get("rgb_resize_size", [224, 224]))
        self.hand_qpos_dim = inference_config.get("hand_qpos_dim", self.hand_qpos_dim)
        camera_topics = inference_config["camera_topics"]
        camera_names = inference_config["camera_names"]
        self.observations_cfg = inference_config["observations"]  # obs_key -> ros topic
        self.actions_cfg = inference_config["actions"]
        self.arm_command_frame = inference_config.get("arm_command_frame")

        self.lock = Lock()
        self.observation_callbacks = MutuallyExclusiveCallbackGroup()

        # Relay only messages generated by this node. External messages sent
        # to the observable policy topics cannot pass through to the robot.
        self.action_pubs = {}
        self.control_pubs = {}
        for key, spec in self.actions_cfg.items():
            msg_type = PoseStamped if self._is_arm_key(key) else Float32MultiArray
            self.action_pubs[key] = self.create_publisher(msg_type, f"/policy_inference/{key}", 10)
            if not self.preview:
                self.control_pubs[key] = self.create_publisher(msg_type, spec["topic"], 1)

        # --- Observation subscribers + latest-value buffers (one per obs key) ---
        self.obs_values = {key: None for key in self.observations_cfg}
        self.obs_stamps = {key: None for key in self.observations_cfg}
        self.obs_invalidation_gen = 0
        self._last_obs_invalidation_gen = 0
        self.arm_observation_frames = {}
        self.obs_subs = {}
        for key, topic in self.observations_cfg.items():
            if self._is_arm_key(key):
                self.obs_subs[key] = self.create_subscription(
                    PoseStamped, topic, partial(self.arm_obs_callback, key=key), 10,
                    callback_group=self.observation_callbacks,
                )
            else:
                self.obs_subs[key] = self.create_subscription(
                    Float32MultiArray, topic, partial(self.hand_obs_callback, key=key), 10,
                    callback_group=self.observation_callbacks,
                )

        # --- Camera listeners ---
        self.camera_listeners = [
            CameraListener(camera_topic, camera_name, self)
            for camera_topic, camera_name in zip(camera_topics, camera_names)
        ]

        # --- Utils ---
        self.bridge = CvBridge()

        # --- Load policy ---
        print(f"About to load policy")
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(self.policy_ckpt_path)))
        if os.path.isfile(os.path.join(run_dir, "meta.json")):
            # meta policy (meta_policy.py): children + cube/colour detector + scripted layers
            import sys
            sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))   # meta_policy.py, cube_detector.py
            from meta_policy import MetaPolicy, fetch_child
            arm_key = next(k for k in self.actions_cfg if self._is_arm_key(k))
            hand_key = next(k for k in self.actions_cfg if not self._is_arm_key(k))
            self.policy = MetaPolicy(self.policy_ckpt_path, self.load_policy, log=self.get_logger().info,
                                     arm_key=arm_key, hand_key=hand_key, colour=self.cube_colour,
                                     fetch=fetch_child)
        else:
            self.policy = self.load_policy(self.policy_ckpt_path)
        self.policy.reset_policy()

        # --- State variables ---
        self.running_policy = False
        self.log_file = None
        self.log_filename = None
        self.step_idx = 0
        self.policy_stamp = None
        self.arm_init_deadline = None
        self.arm_init_settled_at = None
        self.arm_init_failed = False

        # --- Command Subscriber ---
        self.command_sub = self.create_subscription(
            ROSString, "/model_inference_command", self.command_callback, 10
        )

        # --- Timer for policy execution ---
        self.policy_timer = self.create_timer(1 / self.control_freq_hz, self.run_policy_cb)
        if self.record_episodes and self.episode_dir and os.path.isdir(os.path.join(self.episode_dir, "rosbag2")):
            self.pending = {"kind": "leftover", "meta": None, "step_log": None}
            self.get_logger().warn("An unsaved recording from a previous session exists: save (s) or discard (d) it.")
        self.publish_state()
        # Maintain a step counter to name groups incrementally

    def command_callback(self, msg: ROSString):
        """Handle commands received via /model_inference_command."""
        command = msg.data.strip().lower()
        if command == "start":
            if self.arm_init_deadline is not None or self.arm_init_failed:
                self.get_logger().warn("Arm initialization is pending or failed. Finish it, retry init_arm, or reset.")
                return
            if not self.running_policy:
                if self.decision_needed():
                    return
                if hasattr(self.policy, "start_episode"):
                    self.policy.start_episode()
                else:
                    self.policy.reset_policy()
                self.start_episode_recording()  # record describe() after the new episode is initialized
                self.start_logging()
                self.policy_stamp = None
                self.running_policy = True
                self.get_logger().info("Policy started.")
                self.publish_state()
        elif command == "stop":
            if self.arm_init_deadline is not None:
                self.abort_arm_init("stopped by operator")
            if self.running_policy:
                self.running_policy = False
                step_log = self.log_filename
                self.stop_logging()
                self.get_logger().info("Policy stopped.")
                self.hold_episode("stopped by operator", step_log)
                self.publish_state()
        elif command == "save":
            self.save_pending()
        elif command == "discard":
            # Throw away a bad run: the stopped/running one (deleted from disk at once), or else the last saved
            # one of this session (local + Hugging Face).
            self.discard_episode()
        elif command == "reset":
            if self.running_policy or self.arm_init_deadline is not None:
                self.get_logger().warn("Stop policy execution or arm initialization before resetting.")
                return
            self.policy.reset_policy()
            self.policy_stamp = None
            self.arm_init_failed = False
            self.get_logger().info("Policy state reset.")
        elif command == "init_arm":
            self.start_arm_init()
        elif command == "init_arm_release":     # lab eval: carry the cube home, then open the hand there
            self.start_arm_init(release=True)
        elif command == "arm_home_here":
            self.set_arm_home_here()
        elif command.startswith("arm_home_pose:"):
            self.set_arm_home_pose(command.split(":", 1)[1])
        elif command.startswith("colour"):
            colour = command[len("colour"):].strip(" :=")
            if self.running_policy:
                self.get_logger().warn("Stop the policy before changing the cube colour.")
            elif colour not in ("red", "blue", "yellow"):
                self.get_logger().warn(f"Unknown colour {colour!r}: use red, blue or yellow.")
            else:
                self.cube_colour = colour
                if hasattr(self.policy, "set_colour"):
                    self.policy.set_colour(colour)
                self.get_logger().info(f"Cube colour: {colour}")
                self.publish_state()
        elif command == "quit":
            if self.pending is not None:
                self.get_logger().warn("Quitting with an unsaved recording; you'll be asked to save or discard it next time.")
            self.get_logger().info("Exiting.")
            rclpy.try_shutdown()
        else:
            self.get_logger().warn(f"Unknown command: {command}")

    # ---------- deployment recording (demo logger services) ----------
    def call_logger(self, name, then=None, on_fail=None):
        client = self.logger_clients[name]
        if not client.service_is_ready():
            self.get_logger().error(f"Deployment recording: /demo_logger/{name} not available, episode not recorded.")
            return
        future = client.call_async(Trigger.Request())

        def done(f):
            result = f.result()
            if result is None or not result.success:
                msg = result.message if result is not None else "no response"
                self.get_logger().warn(f"Deployment recording: {name} failed: {msg}")
                if on_fail is not None:
                    on_fail(msg)
            elif then is not None:
                then(result)
        future.add_done_callback(done)

    def start_episode_recording(self):
        if not self.record_episodes:
            return
        free_gb = self.free_gb()
        if free_gb < self.min_free_gb:
            self.get_logger().error(
                f"Deployment recording skipped: only {free_gb:.0f} GB free (min {self.min_free_gb:.0f} GB). "
                "Move data off the laptop.")
            self.episode_meta = None
            return
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(self.policy_ckpt_path)))

        def read(path):
            try:
                with open(path) as f:
                    return dict(line.split(": ", 1) for line in f.read().splitlines() if ": " in line)
            except OSError:
                return None
        ws = os.path.expanduser("~/rwr_humble_ws")
        self.episode_meta = {
            "type": "policy_deployment",
            "task": self.task,
            "cube_colour": self.cube_colour,
            "policy_info": self.policy.describe() if hasattr(self.policy, "describe") else {"kind": "rwr_il"},
            "run": os.path.basename(run_dir),
            "checkpoint": os.path.basename(self.policy_ckpt_path),
            "policy_ckpt_path": os.path.abspath(self.policy_ckpt_path),
            "preview": self.preview,
            "control_freq_hz": self.control_freq_hz,
            "inference_cfg_file": os.path.basename(self.inference_cfg_file),
            "train_code_version": read(os.path.join(run_dir, "CODE_VERSION")),
            "rwr_system_code_version": read(os.path.join(ws, "src", "rwr_system", "CODE_VERSION")),
            "rwr_il_code_version": read(os.path.join(ws, "rwr_il", "CODE_VERSION")),
            "host": socket.gethostname(),
            "start_time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        }
        self.call_logger("start_recording")

    # ---------- save / discard decision ----------
    def publish_state(self):
        if self.running_policy:
            state, detail = "running", "Policy running (recording)" if self.episode_meta else "Policy running"
        elif self.pending is not None:
            state = "pending"
            detail = ("Unsaved recording from a previous session" if self.pending["kind"] == "leftover"
                      else f"Run stopped after {self.pending['meta']['steps']} steps")
        else:
            state, detail = "idle", "Ready"
        self.state_pub.publish(ROSString(data=json.dumps({
            "state": state, "detail": detail, "recording": bool(self.record_episodes),
            "last_saved": self.last_episode, "colour": self.cube_colour,
            # arm return (init_arm): moving / failed / None; arm_home = the target pose, if any
            "arm_init": "moving" if self.arm_init_deadline is not None else "failed" if self.arm_init_failed else None,
            "arm_home": None if self.arm_init_target is None else [round(float(v), 4) for v in self.arm_init_target],
            "policy_kind": "t2wm" if hasattr(self.policy, "describe") else "rwr_il"})))

    def decision_needed(self):
        """True (and tell the operator) while a stopped run waits for save/discard."""
        if not self.record_episodes:
            return False
        if self.pending is None and self.episode_dir and os.path.isdir(os.path.join(self.episode_dir, "rosbag2")):
            self.pending = {"kind": "leftover", "meta": None, "step_log": None}  # e.g. launch stopped with Ctrl+C
        if self.pending is None:
            return False
        self.get_logger().warn("Save (s) or discard (d) the last recording before starting the policy again.")
        self.publish_state()
        return True

    def hold_episode(self, reason, step_log):
        """Stop recording but keep the run until the operator saves or discards it."""
        if not self.record_episodes or self.episode_meta is None:
            return
        meta = dict(self.episode_meta, steps=self.step_idx, stop_reason=reason,
                    stop_time=datetime.now().astimezone().isoformat(timespec="milliseconds"))
        self.episode_meta = None
        self.pending = {"kind": "run", "meta": meta, "step_log": step_log}
        self.call_logger("stop_recording")
        self.get_logger().info("Recording stopped. Save (s) or discard (d) it.")

    def save_pending(self):
        if self.running_policy:
            self.get_logger().warn("Stop the policy first, then save.")
            return
        if self.pending is None and not self.decision_needed():
            self.get_logger().warn("Nothing to save.")
            return
        pending, self.pending = self.pending, None

        def saved(result):
            match = re.search(r"(\S+)\.h5", result.message or "")
            self.last_episode = match.group(1) if match else None
            if pending["meta"] is not None:
                self.add_episode_note(pending["meta"])
            self.attach_step_log(pending["step_log"], result.message)
            self.get_logger().info(f"Saved episode {self.last_episode}; it uploads to Hugging Face in the background.")
            self.publish_state()
        self.call_logger("save_recording", then=saved)
        self.publish_state()

    def free_gb(self):
        return shutil.disk_usage(os.path.expanduser("~")).free / 1e9

    def check_disk_space(self):
        if self.episode_meta is not None and self.free_gb() < self.min_free_gb:
            self.get_logger().error(
                f"Deployment recording stopped early: under {self.min_free_gb:.0f} GB free. The policy keeps running.")
            self.stop_episode_recording("disk almost full")  # saved right away; step log stays in policy_steps/

    def stop_episode_recording(self, reason, step_log=None):
        if not self.record_episodes or self.episode_meta is None:
            return
        meta = dict(self.episode_meta, steps=self.step_idx, stop_reason=reason,
                    stop_time=datetime.now().astimezone().isoformat(timespec="milliseconds"))
        self.episode_meta = None

        def saved(result):
            match = re.search(r"(\S+)\.h5", result.message or "")
            self.last_episode = match.group(1) if match else None
            self.add_episode_note(meta)
            self.attach_step_log(step_log, result.message)
        self.call_logger("stop_recording", then=lambda r: self.call_logger("save_recording", then=saved))

    def discard_episode(self):
        if not self.record_episodes:
            self.get_logger().warn("Not recording (record:=false): nothing to discard.")
            return
        if self.running_policy:
            self.running_policy = False
            step_log = self.log_filename
            self.episode_meta = None
            self.stop_logging()
            self.pending = {"kind": "run", "meta": None, "step_log": step_log}
            self.get_logger().info("Policy stopped.")
        if self.pending is not None or self.decision_needed():
            pending, self.pending = self.pending, None
            if pending["step_log"] and os.path.exists(pending["step_log"]):
                os.remove(pending["step_log"])

            def discarded(result):
                self.get_logger().info("Recording discarded and deleted from disk.")
                self.publish_state()
            self.call_logger("discard_recording", then=discarded)
            self.publish_state()
            return
        if self.last_episode is None:
            self.get_logger().warn("No saved episode in this session to discard. Delete older ones on Hugging Face.")
            return
        stem, self.last_episode = self.last_episode, None
        step_log = os.path.join(self.episode_dir, f"{stem}.policy_steps.hdf5")

        def deleted(result):
            if os.path.exists(step_log):
                os.remove(step_log)
            self.get_logger().info(f"Discarded episode {stem}: deleted locally, Hugging Face deletion queued.")
            self.publish_state()
        self.call_logger("delete_last_recording", then=deleted)

    def attach_step_log(self, step_log, save_message):
        """Move the closed step log next to its episode: <episode>.policy_steps.hdf5 (uploaded with it)."""
        match = re.search(r"(\S+)\.h5", save_message or "")
        if not step_log or not self.episode_dir or match is None or not os.path.exists(step_log):
            return
        target = os.path.join(self.episode_dir, f"{match.group(1)}.policy_steps.hdf5")
        try:
            os.replace(step_log, target)
        except OSError as e:
            self.get_logger().warn(f"Step log stays at {step_log}: {e}")

    def add_episode_note(self, meta):
        """Store the deployment metadata with the saved episode (<episode>.notes.json, synced to HF)."""
        if not self.note_client.service_is_ready():
            return
        value = ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=json.dumps(meta)[:8000])
        req = SetParametersAtomically.Request(parameters=[Parameter(name="note", value=value)])
        self.note_client.call_async(req).add_done_callback(lambda f: self.get_logger().info(
            f"Deployment episode saved: {f.result().result.reason if f.result() else 'note failed'}"))

    def start_logging(self):
        """Start a new log file for the policy."""
        if self.log_file is not None:
            self.log_file.close()
            self.get_logger().info(f"Closed previous log file: {self.log_filename}")

        parent_dir = os.path.dirname(self.policy_ckpt_path)         # -> /.../20250117-231131_egocentric/checkpoints
        parent_parent_dir = os.path.dirname(parent_dir)             # -> /.../20250117-231131_egocentric
        experiment_name = os.path.basename(parent_parent_dir)       # -> 20250117-231131_egocentric

        ckpt_filename = os.path.basename(self.policy_ckpt_path)     # -> checkpoint_2150.pth
        ckpt_name_no_ext = os.path.splitext(ckpt_filename)[0]       # -> checkpoint_2150

        # 2) Use current time as the experiment timestamp
        current_time = time.strftime("%Y%m%d-%H%M%S")

        # 3) Construct the log filename
        self.logfile_folder = f"{experiment_name}-{ckpt_name_no_ext}"
        self.logfile_name = f"{current_time}.hdf5"
        os.makedirs(os.path.join(self.logfile_root, self.logfile_folder), exist_ok=True)
        # 4) Now open your HDF5 log file
        self.log_filename = os.path.join(self.logfile_root, self.logfile_folder, self.logfile_name)
        self.log_file = h5py.File(self.log_filename, "w")
        self.get_logger().info(f"Started new log file: {self.log_filename}")
        self.step_idx = 0  # Reset step index for the new log file

    def stop_logging(self):
        """Stop logging and close the log file."""
        if self.log_file is not None:
            self.log_file.close()
            self.get_logger().info(f"Closed log file: {self.log_filename}")
            self.log_file = None
            self.log_filename = None

    def load_policy(self, ckpt_path):
        """A t2wm student (t2wm.json next to checkpoints/) or an srl_il run. Students share one DINOv2 encoder."""
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(ckpt_path)))
        if os.path.isfile(os.path.join(run_dir, "t2wm.json")):
            import sys
            sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))   # t2wm_policy.py is installed next to us
            from t2wm_policy import T2wmPolicy
            arm_key = next(k for k in self.actions_cfg if self._is_arm_key(k))
            hand_key = next(k for k in self.actions_cfg if not self._is_arm_key(k))
            policy = T2wmPolicy(ckpt_path, colour=self.cube_colour, frame=self.get_parameter("t2wm_frame").value,
                                log=self.get_logger().info, arm_key=arm_key, hand_key=hand_key,
                                encoder=getattr(self, "_t2wm_encoder", None))
            self._t2wm_encoder = policy.enc
            return policy
        return get_policy_from_ckpt(ckpt_path)

    def rosimg_to_numpy_resized(self, img, crop,  K=None, D=None, rot90_k=0):
        """
        crop: top, bottom, left, right
        rot90_k, calles np.rot90, counterclockwise
        """
        img = self.bridge.imgmsg_to_cv2(img, "rgb8")
        h, w = img.shape[:2]
        DIM = (w, h)

        if K is not None and D is not None:
            K = np.array(K).reshape(3, 3)
            D = np.array(D).reshape(4, 1)

            new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, DIM, np.eye(3), balance=0.1
            )
            map1, map2 = cv2.fisheye.initUndistortRectifyMap(
                K, D, np.eye(3), new_K, DIM, cv2.CV_16SC2
            )
            undistorted_img = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
            img = undistorted_img

        img = img[crop[0]:crop[1], crop[2]:crop[3]]

        resized = cv2.resize(img, self.resize_image_size).transpose(2, 0, 1) / 255.0
        if rot90_k != 0:
            resized = np.ascontiguousarray(np.rot90(resized, k=rot90_k, axes=(1, 2)))
        return resized

    def __del__(self):
        """Close the log file in destructor to handle Ctrl+C shutdown."""
        if hasattr(self, 'log_file') and self.log_file is not None:
            self.log_file.close()
            print(f"HDF5 file {self.log_filename} closed.")

    def start_arm_init(self, release=False):
        if not self.allow_arm_init or self.running_policy or self.arm_init_deadline is not None:
            self.get_logger().warn("init_arm requires live mode, allow_arm_init, and an idle policy.")
            return
        output = self.control_pubs.get("actions_arm")
        if (
            self.arm_init_target is None
            or not self.arm_command_frame
            or self.actions_cfg.get("actions_arm", {}).get("topic") != "/right/arm/end_effector_pose_cmd"
            or self.observations_cfg.get("qpos_arm") != "/right/arm/end_effector_pose"
            or output is None
            or output.get_subscription_count() == 0
        ):
            self.abort_arm_init("set a verified arm_init_pose and frame and check the right-arm controller connection")
            return
        self.arm_init_failed = False
        self.arm_init_settled_at = None
        self.arm_init_cmd = None          # set from the measured pose on the first tick
        self.arm_init_prev = None
        self.arm_init_stale_since = None
        self.arm_init_best = None
        self.arm_init_progress_at = None
        self.arm_init_release = release and self.hand_open_pose is not None and "actions_hand" in self.control_pubs
        self.arm_init_release_t0 = None
        if release and not self.arm_init_release:
            self.get_logger().warn("init_arm_release: no hand pose remembered or no hand output: the hand won't open.")
        self.arm_init_deadline = time.monotonic() + 90.0
        self.get_logger().info("Arm initialization started.")
        self.publish_state()

    def set_arm_home_here(self):
        """Use the arm's current measured pose as the init_arm target (lab eval: return here between rollouts)."""
        if not self.allow_arm_init or self.running_policy or self.arm_init_deadline is not None:
            self.get_logger().warn("arm_home_here requires live mode, allow_arm_init, and an idle policy.")
            return
        with self.lock:
            current = self.obs_values.get("qpos_arm")
            stamp = self.obs_stamps.get("qpos_arm")
            frame = self.arm_observation_frames.get("qpos_arm")
        if (
            current is None or not np.isfinite(current).all()
            or not np.isclose(np.linalg.norm(current[3:]), 1.0, atol=0.001)
            or self.observation_problems({"qpos_arm": stamp})
            or not self.arm_command_frame or frame != self.arm_command_frame
        ):
            self.get_logger().warn("arm_home_here: right-arm feedback is missing, stale, or in a different frame.")
            return
        self.arm_init_target = np.array(current, dtype=np.float64)
        self.remember_hand_open_pose()
        self.arm_init_failed = False
        self.get_logger().info(f"Arm home set to the current pose {np.round(self.arm_init_target, 4).tolist()}.")
        self.publish_state()

    def remember_hand_open_pose(self):
        """The hand joints now (the lab eval sets the home before rollout 1, with the hand open) = where
        init_arm_release opens the hand to."""
        with self.lock:
            hand = self.obs_values.get("qpos_hand")
            stamp = self.obs_stamps.get("qpos_hand")
        if hand is None or not np.isfinite(hand).all() or self.observation_problems({"qpos_hand": stamp}):
            self.get_logger().warn("No fresh hand state: the hand will not be opened at the arm home.")
            self.hand_open_pose = None
        else:
            self.hand_open_pose = np.array(hand, dtype=np.float32)
            self.get_logger().info(f"Hand open pose for the arm return: {np.round(self.hand_open_pose, 2).tolist()}")

    def set_arm_home_pose(self, text):
        """init_arm target from the command: {"pose": [x, y, z, qx, qy, qz, qw], "frame": <arm command frame>}
        (the rollout app sends the teleop's saved home, ~/.config/rwr/arm_home_right.json)."""
        if not self.allow_arm_init or self.running_policy or self.arm_init_deadline is not None:
            self.get_logger().warn("arm_home_pose requires live mode, allow_arm_init, and an idle policy.")
            return
        try:
            d = json.loads(text)
            pose = np.asarray(d["pose"], dtype=np.float64)
            frame = str(d.get("frame", ""))
            if pose.shape != (7,) or not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1.0,
                                                                                    atol=0.001):
                raise ValueError("pose must be [x, y, z, qx, qy, qz, qw] with a unit quaternion")
            if not self.arm_command_frame or frame != self.arm_command_frame.lower():
                raise ValueError(f"frame {frame!r} is not the arm command frame {self.arm_command_frame!r}")
            # plausibility for a Panda in front of its base: not below the table, within reach
            if not (0.05 <= pose[2] <= 0.9) or np.linalg.norm(pose[:3]) > 0.9:
                raise ValueError(f"position {np.round(pose[:3], 3).tolist()} is out of the expected workspace")
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            self.get_logger().error(f"arm_home_pose refused: {e}")
            return
        self.arm_init_target = pose
        self.remember_hand_open_pose()
        self.arm_init_failed = False
        self.get_logger().info(f"Arm home set to {np.round(pose, 4).tolist()} ({frame}).")
        self.publish_state()

    def abort_arm_init(self, reason):
        self.arm_init_deadline = None
        self.arm_init_failed = True
        self.get_logger().error(f"Arm initialization stopped: {reason}.")
        self.publish_state()

    # init_arm motion: the command walks from the measured start pose to the target at a fixed speed. Under the
    # impedance controller the arm trails its command (station, policy runs: median 3 cm / 9 deg, up to 13 cm /
    # 40 deg), so the command may lead the measured pose by up to ARM_INIT_MAX_LEAD (about what the policy itself
    # commands) and waits there if the arm falls behind. If the arm gets no closer to the target for
    # ARM_INIT_NO_PROGRESS_S (blocked, holding against something) the motion is aborted.
    ARM_INIT_STEP_M, ARM_INIT_STEP_RAD = 0.005, np.deg2rad(1.5)    # per 10 Hz tick: 5 cm/s, 15 deg/s
    ARM_INIT_MAX_LEAD_M, ARM_INIT_MAX_LEAD_RAD = 0.12, np.deg2rad(35.0)
    ARM_INIT_DONE_M, ARM_INIT_DONE_RAD = 0.05, np.deg2rad(20.0)  # arrived: command at target, arm settled within this
    ARM_INIT_NO_PROGRESS_S = 5.0
    ARM_INIT_STALE_S = 1.5                                      # feedback may lag this long (pause) before aborting
    ARM_INIT_HAND_OPEN_S, ARM_INIT_DROP_WAIT_S = 1.0, 1.5       # init_arm_release: open over 1 s, then wait

    def run_arm_init(self):
        now = time.monotonic()
        if now >= self.arm_init_deadline:
            self.abort_arm_init("target not reached within 90 s")
            return
        with self.lock:
            current = self.obs_values["qpos_arm"]
            stamp = self.obs_stamps["qpos_arm"]
            frame = self.arm_observation_frames.get("qpos_arm")
        if (
            current is None or not np.isfinite(current).all()
            or not np.isclose(np.linalg.norm(current[3:]), 1.0, atol=0.001)
            or frame != self.arm_command_frame
        ):
            self.abort_arm_init("right-arm feedback is missing or in a different frame")
            return
        if self.observation_problems({"qpos_arm": stamp}):
            # a short lag (CPU busy, e.g. the background episode save): hold the command, don't advance
            self.arm_init_stale_since = self.arm_init_stale_since or now
            if now - self.arm_init_stale_since > self.ARM_INIT_STALE_S:
                self.abort_arm_init(f"right-arm feedback stale for over {self.ARM_INIT_STALE_S:g} s")
            return
        self.arm_init_stale_since = None

        if self.arm_init_release_t0 is not None:     # at home: open the hand, wait for the cube to drop
            t = now - self.arm_init_release_t0
            start = self.arm_init_hand_from if self.arm_init_hand_from is not None else self.hand_open_pose
            a = min(1.0, t / self.ARM_INIT_HAND_OPEN_S)
            hand_cmd = ((1 - a) * start + a * self.hand_open_pose).astype(np.float32)
            stamp_msg = self.get_clock().now().to_msg()
            self.control_pubs["actions_arm"].publish(self.pose_message(self.arm_init_cmd, stamp_msg))
            self.control_pubs["actions_hand"].publish(numpy_to_float32_multiarray(hand_cmd))
            if t >= self.ARM_INIT_HAND_OPEN_S + self.ARM_INIT_DROP_WAIT_S:
                self.arm_init_deadline = None
                self.arm_init_release_t0 = None
                self.get_logger().info("Hand opened at the arm home (cube dropped). Ready for start.")
                self.publish_state()
            return

        def gap(a, b):
            return (np.linalg.norm(a[:3] - b[:3]),
                    (Rotation.from_quat(a[3:]) * Rotation.from_quat(b[3:]).inv()).magnitude())

        if self.arm_init_cmd is None:
            self.arm_init_cmd = np.array(current, dtype=np.float64)
        cmd, target = self.arm_init_cmd, self.arm_init_target
        lead_m, lead_rad = gap(cmd, current)
        if lead_m <= self.ARM_INIT_MAX_LEAD_M and lead_rad <= self.ARM_INIT_MAX_LEAD_RAD:
            offset = target[:3] - cmd[:3]
            distance = np.linalg.norm(offset)
            if distance > self.ARM_INIT_STEP_M:
                offset *= self.ARM_INIT_STEP_M / distance
            rot = Rotation.from_quat(cmd[3:])
            correction = (Rotation.from_quat(target[3:]) * rot.inv()).as_rotvec()
            angle = np.linalg.norm(correction)
            if angle > self.ARM_INIT_STEP_RAD:
                correction *= self.ARM_INIT_STEP_RAD / angle
            cmd = np.concatenate([cmd[:3] + offset, (Rotation.from_rotvec(correction) * rot).as_quat()])
            self.arm_init_cmd = cmd

        to_go_m, to_go_rad = gap(target, current)
        cmd_m, cmd_rad = gap(target, cmd)
        score = to_go_m + 0.1 * to_go_rad      # 1 cm ~ 5.7 deg
        if self.arm_init_best is None or score < self.arm_init_best - 0.005:
            self.arm_init_best, self.arm_init_progress_at = score, now
        elif now - self.arm_init_progress_at > self.ARM_INIT_NO_PROGRESS_S and not (
                cmd_m < 1e-4 and cmd_rad < 1e-3):
            self.abort_arm_init(f"the arm got no closer for {self.ARM_INIT_NO_PROGRESS_S:g} s "
                                f"({to_go_m * 100:.0f} cm, {np.degrees(to_go_rad):.0f} deg to go): blocked?")
            return
        moved = 0.0 if self.arm_init_prev is None else np.linalg.norm(current[:3] - self.arm_init_prev[:3])
        self.arm_init_prev = np.array(current)
        # arrived: the command is at the target and the arm has stopped. It settles where the controller holds it,
        # a few cm / deg off; anything within the lead limits counts (warned when outside the DONE margin).
        if cmd_m < 1e-4 and cmd_rad < 1e-3 and to_go_m <= self.ARM_INIT_MAX_LEAD_M \
                and to_go_rad <= self.ARM_INIT_MAX_LEAD_RAD and moved < 0.002:
            if self.arm_init_settled_at is None:
                self.arm_init_settled_at = now
            elif now - self.arm_init_settled_at >= 0.5:
                off = f"{to_go_m * 100:.1f} cm, {np.degrees(to_go_rad):.1f} deg off"
                if self.arm_init_release:
                    self.arm_init_release = False
                    self.arm_init_release_t0 = now
                    with self.lock:
                        hand_now = self.obs_values.get("qpos_hand")
                    self.arm_init_hand_from = None if hand_now is None else np.array(hand_now, dtype=np.float32)
                    self.get_logger().info(f"Arm at home ({off}): opening the hand.")
                    self.control_pubs["actions_arm"].publish(self.pose_message(cmd, self.get_clock().now().to_msg()))
                    return
                self.arm_init_deadline = None
                if to_go_m <= self.ARM_INIT_DONE_M and to_go_rad <= self.ARM_INIT_DONE_RAD:
                    self.get_logger().info(f"Arm reached init pose ({off}). Ready for start.")
                else:
                    self.get_logger().warn(f"Arm settled near the init pose but {off} (controller offset?). "
                                           "Ready for start.")
                self.publish_state()
        else:
            self.arm_init_settled_at = None
        self.control_pubs["actions_arm"].publish(self.pose_message(cmd, self.get_clock().now().to_msg()))

    def pose_message(self, action, stamp):
        msg = PoseStamped()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = action[:3].astype(np.float64)
        (
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        ) = action[3:7].astype(np.float64)
        msg.header.stamp = stamp
        msg.header.frame_id = self.arm_command_frame or "panda_link0"
        return msg

    def publish(self, action_dict: dict):
        """Publish each generated action and, in live mode, relay it to the controller."""
        stamp = self.get_clock().now().to_msg()
        messages = {}
        for key, action in action_dict.items():
            if not np.isfinite(action).all():
                self.discard_actions(f"invalid {key} action")
                return False
            if self._is_arm_key(key):
                if action.shape != (7,) or not np.isclose(np.linalg.norm(action[3:]), 1.0, atol=0.001):
                    self.discard_actions(f"invalid {key} pose")
                    return False
                messages[key] = self.pose_message(action, stamp)
            else:
                if action.shape != (self.hand_qpos_dim,):
                    self.discard_actions(f"invalid {key} hand shape {action.shape}")
                    return False
                messages[key] = numpy_to_float32_multiarray(action)

        self.policy_stamp = stamp
        for key, msg in messages.items():
            self.action_pubs[key].publish(msg)
            if key in self.control_pubs:
                self.control_pubs[key].publish(msg)
        return True

    def arm_obs_callback(self, msg: PoseStamped, key: str):
        """Callback to record the current pose for an arm observation key."""
        pose = msg.pose
        position = [pose.position.x, pose.position.y, pose.position.z]
        quaternion = [
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ]
        frame = msg.header.frame_id
        if (not np.isfinite(position + quaternion).all()
                or not np.isclose(np.linalg.norm(quaternion), 1.0, atol=0.001)):
            self._invalidate_obs(key, f"{key} expected finite XYZ and a unit quaternion")
            return
        if self.arm_command_frame and frame != self.arm_command_frame:
            with self.lock:
                self.obs_values[key] = None
                self.obs_stamps[key] = None
                self.obs_invalidation_gen += 1
            self.get_logger().warn(
                f"{key} frame {frame!r} differs from {self.arm_command_frame!r}",
                throttle_duration_sec=2.0,
            )
            return
        with self.lock:
            self.obs_values[key] = np.concatenate([position, quaternion])
            self.obs_stamps[key] = msg.header.stamp
            self.arm_observation_frames[key] = frame

    def _invalidate_obs(self, key: str, reason: str):
        with self.lock:
            self.obs_values[key] = None
            self.obs_stamps[key] = None
            self.obs_invalidation_gen += 1
        self.get_logger().warn(reason, throttle_duration_sec=2.0)

    def hand_obs_callback(self, msg: Float32MultiArray, key: str):
        """Callback to record the current joint state for a hand observation key."""
        try:
            state = float32_multiarray_to_numpy(msg)
        except Exception as exc:
            self._invalidate_obs(key, f"{key} malformed Float32MultiArray payload: {exc}")
            return
        if state.ndim != 1 or len(state) != self.hand_qpos_dim or not np.isfinite(state).all():
            self._invalidate_obs(
                key,
                f"{key} expected {self.hand_qpos_dim} finite hand joints, got shape {state.shape}",
            )
            return
        with self.lock:
            self.obs_values[key] = state.astype(np.float64, copy=True)
            self.obs_stamps[key] = self.get_clock().now().to_msg()

    def get_current_observations(self):
        """Gather current observations from cameras, arm(s), and hand(s)."""
        images_and_stamps = {cam.name: cam.get_im() for cam in self.camera_listeners}
        with self.lock:
            state_obs = dict(self.obs_values)
            stamp_dict = dict(self.obs_stamps)
            self._last_obs_invalidation_gen = self.obs_invalidation_gen
        images = {key: value[0] for key, value in images_and_stamps.items()}
        stamp_dict.update({key: value[1] for key, value in images_and_stamps.items()})
        observations = {**images, **state_obs}
        missing = [key for key, value in observations.items() if value is None]
        if missing or self.observation_problems(stamp_dict):
            return None, stamp_dict

        # Convert ROS images to numpy arrays only after all inputs are available.
        if missing_keys:=(set(self.rgb_process_dict.keys()) - set(images.keys())):
            self.get_logger().warning(f"image keys {missing_keys} are defined in rgb_process_dict but not used. \nCheck if the match {images.keys()}" )
        for k,v in images.items():
            crop = (None,None,None,None)
            rot90_k = 0
            K, D = None, None
            if k in self.rgb_process_dict:
                for operations in self.rgb_process_dict[k]:
                    if operations["type"] == "crop":
                        # Crop the image
                        crop = (operations["top"], operations["bottom"],
                                operations["left"], operations["right"])
                    if operations["type"] == "rotate90":
                        # Rotate the image
                        rot90_k = operations["k"]
                    if operations["type"] == "undistort":
                        # Resize the image
                        K, D = operations["K"], operations["D"]
            images[k] = self.rosimg_to_numpy_resized(v, crop, K, D, rot90_k)

        return {**images, **state_obs}, stamp_dict

    def observation_problems(self, stamp_dict):
        now = self.get_clock().now()
        problems = []
        for key, stamp in stamp_dict.items():
            if stamp is None:
                problems.append(f"{key} missing")
                continue
            age = (now - rclpy.time.Time.from_msg(stamp)).nanoseconds / 1e9
            if age < -self.max_clock_skew:
                problems.append(f"{key} stamped {-age:.3f} s in the future (clock skew > {self.max_clock_skew} s)")
            elif age > self.max_observation_age:
                problems.append(f"{key} age {age:.3f} s")
        return problems

    def discard_actions(self, reason):
        getattr(self.policy, "on_discard", self.policy.reset_policy)()
        self.policy_stamp = None
        self.get_logger().warn(f"Policy output paused: {reason}", throttle_duration_sec=2.0)

    def run_policy_cb(self):
        """Compute an action only when every observation is fresh."""
        if self.arm_init_deadline is not None:
            self.run_arm_init()
            return
        if not self.running_policy:
            return

        obs_dict, stamp_dict = self.get_current_observations()
        obs_gen = self._last_obs_invalidation_gen
        problems = self.observation_problems(stamp_dict)
        if obs_dict is None or problems:
            self.discard_actions(", ".join(problems) or "missing observation")
            return

        dbg_info = {} if self.logfile_root != "" else None
        # Convert to torch tensors, run policy
        with torch.inference_mode():
            obs_torch = {k: torch.tensor(v).float().unsqueeze(0) for k, v in obs_dict.items()} # add batch dimension
            actions = self.policy.predict_action(obs_torch, dbg_info)
            action_dict = {key: actions[key][0].cpu().numpy() for key in self.actions_cfg}

        problems = self.observation_problems(stamp_dict)
        if problems:
            self.discard_actions(", ".join(problems))
            return

        # Drop in-flight output if any observation callback invalidated state during inference.
        with self.lock:
            invalidated = (
                self.obs_invalidation_gen != obs_gen
                or any(self.obs_values[k] is None for k in self.obs_values)
            )
        if invalidated:
            self.discard_actions("observation invalidated during inference")
            return

        # Warn about the gap between action publications.
        if self.policy_stamp is not None:
            time_diff = rclpy.time.Time.from_msg(self.get_clock().now().to_msg()) - rclpy.time.Time.from_msg(self.policy_stamp)
            if time_diff.nanoseconds / 1e9 > self.max_observation_age:
                self.get_logger().warn(f"Policy execution is too slow ({time_diff.nanoseconds / 1e9:.3f} s).")
        if not self.publish(action_dict):
            return

        # Log the actions if logging is enabled
        if self.log_file is not None:
            # Log actions in actions/{key} format
            action_group = self.log_file.create_group(f"step_{self.step_idx}/actions")
            for k, v in action_dict.items():
                action_group.create_dataset(f"{k}", data=v)

            # publish time (ns, ROS clock): aligns steps with the deployment recording's timestamps
            self.log_file[f"step_{self.step_idx}"].create_dataset(
                "stamp_ns", data=np.int64(rclpy.time.Time.from_msg(self.policy_stamp).nanoseconds))

            # Log observations in obs_{k} format
            obs_group = self.log_file.create_group(f"step_{self.step_idx}/observations")
            for k, v in obs_dict.items():
                if np.ndim(v) == 3 and self.log_images != "float":
                    if self.log_images == "none":
                        continue
                    pixels = np.rint(np.asarray(v) * 255.0).astype(np.uint8)  # exact: model input = uint8 / 255
                    if np.array_equal(pixels / 255.0, v):
                        obs_group.create_dataset(f"{k}", data=pixels).attrs["scale"] = 1.0 / 255.0
                        continue  # otherwise (not exactly uint8 / 255) fall through and keep the float image
                obs_group.create_dataset(f"{k}", data=v)

            # Log debug information in dbg/{k} format (if available)
            if dbg_info is not None:
                dbg_group = self.log_file.create_group(f"step_{self.step_idx}/dbg")
                for k, v in dbg_info.items():
                    if isinstance(v, torch.Tensor) or isinstance(v, np.ndarray):
                        if isinstance(v, torch.Tensor):
                            v = v.detach().cpu()
                        dbg_group.create_dataset(f"{k}", data=v)
            self.log_file.flush()
            self.step_idx += 1

def main(args=None):
    rclpy.init(args=args)
    node = PolicyPlayerAgent()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.stop_logging()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
