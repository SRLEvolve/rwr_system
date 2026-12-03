from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import os
from ament_index_python.packages import get_package_share_directory

# Run an imitation learning policy with the camera and robot feedback streams
# that match the training data.
#
# ros2 launch experiments run_policy_inference.launch.py policy_ckpt_path:=/path/to/policy.ckpt
#
# record:=true (default): every start..stop of the policy is one episode, recorded by the demo logger with
# cfgs/logger/deployment_right.yaml (both cameras, Franka pose/command/joint states, ORCA joints/commands/temps,
# raw policy outputs) into <record_path>/<dataset_name>/<time>.h5, plus <time>.notes.json with the policy
# metadata. hf_upload:=true (default) sends each finished episode to the HF dataset hf_repo (public, gated: downloads
# need an approved access request) and deletes the local copy once every file is confirmed there. With
# hf_upload:=false episodes stay on the laptop; move them to Brev with `tools/station.sh to-brev` (Task2 repo).
# Don't run this together with record_demonstration.

def launch_setup(context, *args, **kwargs):
    # Get the launch arguments
    policy_ckpt_path = LaunchConfiguration('policy_ckpt_path')

    # The inference config carries camera_topics/camera_names and the
    # observation/action <-> ros topic mapping (single- or dual-arm).
    inference_cfg_file = LaunchConfiguration('inference_cfg_file').perform(context)
    if inference_cfg_file == '':
        inference_cfg_file = os.path.join(
            get_package_share_directory("experiments"),
            "cfgs",
            "inference_config_cube_sorting.yaml",
        )

    preview = LaunchConfiguration("preview").perform(context) == "true"
    record = LaunchConfiguration("record").perform(context) == "true"
    ckpt = os.path.abspath(os.path.expanduser(policy_ckpt_path.perform(context)))
    run_name = os.path.basename(os.path.dirname(os.path.dirname(ckpt)))
    dataset_name = LaunchConfiguration("dataset_name").perform(context) or \
        f"policy_{run_name}-{os.path.splitext(os.path.basename(ckpt))[0]}"
    record_path = os.path.expanduser(LaunchConfiguration("record_path").perform(context))
    episode_dir = os.path.join(record_path, dataset_name)

    policy_node = Node(
        package='experiments',
        executable='model_inference_node.py',
        name="model_inference",
        output='screen',
        parameters=[{
            "policy_ckpt_path": policy_ckpt_path,
            "inference_cfg_file": inference_cfg_file,
            # 10 Hz step log; while recording: model input images as uint8 (lossless), moved next to its episode
            "logfile_root": os.path.join(episode_dir, "policy_steps") if record else "inference_logs",
            "log_images": "uint8" if record else "float",
            "episode_dir": episode_dir if record else "",
            "record_episodes": record,
            "task": LaunchConfiguration("task").perform(context),
            "cube_colour": LaunchConfiguration("cube_colour").perform(context),
            "t2wm_frame": LaunchConfiguration("t2wm_frame").perform(context),
            "preview": preview,
            "allow_arm_init": LaunchConfiguration("allow_arm_init").perform(context) == "true",
            "arm_init_pose": ParameterValue(LaunchConfiguration("arm_init_pose"), value_type=str),
         }]
    )

    nodes = []
    oakd_config = LaunchConfiguration("oakd_config").perform(context)
    if oakd_config not in ("", "none"):
        nodes.append(Node(
            package="ingress",
            executable="oakd_node.py",
            name="oakd_node",
            output="screen",
            parameters=[{"config_file": oakd_config}],
        ))

    enable_hand_arg = LaunchConfiguration("enable_hand_controller").perform(context)
    start_hand_controller = enable_hand_arg in ("true", "feedback") or (enable_hand_arg == "auto" and not preview)
    if start_hand_controller:
        nodes.append(Node(
            package="hand_control",
            executable="hand_control_node.py",
            name="hand_controller_node",
            namespace="right",
            output="screen",
            parameters=[{
                "hand_controller/hand_name": "orca_v2",
                "hand_controller/hand_chirality": "right",
                "hand_controller/hand_cfg_name": "orcahand_v2",
                "hand_controller/calibrate": False,
                "hand_controller/feedback_only": enable_hand_arg == "feedback",
            }],
        ))

    if record:
        hf_repo = LaunchConfiguration("hf_repo").perform(context)
        nodes.append(Node(
            package="logger",
            executable="logger_node.py",
            name="logger_node",
            output="screen",
            parameters=[{
                "topics_and_types_path": os.path.join(
                    get_package_share_directory("experiments"), "cfgs", "logger", "deployment_right.yaml"),
                "storage_base_path": record_path,
                "data_name": ParameterValue(dataset_name, value_type=str),
                "hf_repo": hf_repo,
            }],
        ))
        if LaunchConfiguration("hf_upload").perform(context) == "true":
            import shutil
            import sys
            from ament_index_python.packages import get_package_prefix
            worker = os.path.join(get_package_prefix("logger"), "lib", "logger", "upload_rollout_videos.py")
            cmd = [sys.executable, worker, "--directory", episode_dir, "--repo", hf_repo,
                   "--crf", LaunchConfiguration("hf_video_crf").perform(context), "--include-existing",
                   "--exit-when-idle", "10"]
            if LaunchConfiguration("hf_delete_after_upload").perform(context) == "true":
                cmd += ["--delete-after-upload", "--delete-grace-minutes", "1"]
            if shutil.which("systemd-run"):
                # Own user service, so uploads finish even after this launch is stopped (Ctrl+C); it exits once
                # nothing is left. A second worker for the same folder waits on the uploader's lock.
                unit = f"policy-upload-{os.getpid()}"
                log = os.path.join(record_path, "upload.log")
                os.makedirs(record_path, exist_ok=True)
                nodes.append(ExecuteProcess(
                    cmd=["systemd-run", "--user", "--collect", f"--unit={unit}", "--nice=10",
                         "--property=IOSchedulingClass=idle", "--", "bash", "-c",
                         " ".join(f"'{c}'" for c in cmd) + f" >> '{log}' 2>&1"],
                    output="screen",
                ))
            else:
                nodes.append(ExecuteProcess(cmd=["nice", "-n", "10", *cmd], output="screen"))

    if LaunchConfiguration("enable_policy_runner").perform(context) == "true":
        nodes.append(Node(
            package="experiments",
            executable="policy_runner.py",
            name="policy_runner",
            output="screen",
            prefix="gnome-terminal --",
        ))

    return [*nodes, policy_node]

def generate_launch_description():
    # Declare launch arguments with default values
    policy_ckpt_arg = DeclareLaunchArgument(
        'policy_ckpt_path',
        default_value='',
        description='The ckpt path of the model to load. There should be `config.yaml` in its directory or parent directory'
    )

    inference_cfg_arg = DeclareLaunchArgument(
        'inference_cfg_file',
        default_value='',
        description='Inference config path. Empty uses the RWR26 cube sorting config.'
    )

    oakd_config_arg = DeclareLaunchArgument(
        "oakd_config",
        default_value=os.path.join(
            get_package_share_directory("experiments"), "cfgs", "cams", "cube_sorting_task.yaml"
        ),
        description="OAK-D camera config path. Set to 'none' if the cameras are already running.",
    )

    enable_hand_controller_arg = DeclareLaunchArgument(
        "enable_hand_controller",
        default_value="auto",
        choices=["auto", "true", "false", "feedback"],
        description="Start the right ORCA v2 controller. 'auto' starts it in live mode. "
                    "'feedback' publishes calibrated joint state without initializing the motors or accepting commands. "
                    "Full control moves the hand to neutral on startup.",
    )

    preview_arg = DeclareLaunchArgument(
        "preview",
        default_value="false",
        choices=["true", "false"],
        description="Keep policy outputs on /policy_inference only. Use enable_hand_controller:=feedback for local ORCA joint state.",
    )
    allow_arm_init_arg = DeclareLaunchArgument(
        "allow_arm_init",
        default_value="false",
        choices=["true", "false"],
        description="Accept an explicit init_arm command in live mode.",
    )
    arm_init_pose_arg = DeclareLaunchArgument(
        "arm_init_pose",
        default_value="",
        description="Operator-confirmed [x, y, z, qx, qy, qz, qw] in the configured arm command frame.",
    )

    record_args = [
        DeclareLaunchArgument("record", default_value="true", choices=["true", "false"],
                              description="Record every policy run as one episode (sim-to-real comparison)."),
        DeclareLaunchArgument("record_path", default_value="~/rwr_humble_ws/data/deployments",
                              description="Root folder for deployment recordings."),
        DeclareLaunchArgument("dataset_name", default_value="",
                              description="Episode folder name. Empty: policy_<run>-<checkpoint>."),
        DeclareLaunchArgument("task", default_value="",
                              description="Task description stored with each episode."),
        DeclareLaunchArgument("cube_colour", default_value="red", choices=["red", "blue", "yellow"],
                              description="Cube colour to sort (input of t2wm students; stored with every episode)."),
        DeclareLaunchArgument("t2wm_frame", default_value="auto", choices=["auto", "sim", "real"],
                              description="t2wm students: sim = apply the fitted sim<->real offsets, real = none, "
                                          "auto = sim unless t2wm.json has calibration params."),
        DeclareLaunchArgument("hf_upload", default_value="true", choices=["true", "false"],
                              description="Upload recorded episodes to the Hugging Face dataset hf_repo."),
        DeclareLaunchArgument("hf_repo", default_value="RWR-EVOLVE/policy-deployments",
                              description="Gated HF dataset for deployment recordings."),
        DeclareLaunchArgument("hf_delete_after_upload", default_value="true", choices=["true", "false"],
                              description="Delete each local episode once all its files are confirmed on HF."),
        DeclareLaunchArgument("enable_policy_runner", default_value="true", choices=["true", "false"],
                              description="Open the keyboard window (Enter start/stop, s save, d discard)."),
        DeclareLaunchArgument("hf_video_crf", default_value="23",
                              description="H.264 quality of the uploaded preview videos (lower = better)."),
    ]

    # Return the LaunchDescription with all the launch arguments and nodes
    return LaunchDescription([
        *record_args,
        policy_ckpt_arg,
        inference_cfg_arg,
        oakd_config_arg,
        enable_hand_controller_arg,
        preview_arg,
        allow_arm_init_arg,
        arm_init_pose_arg,
        OpaqueFunction(function=launch_setup)
    ])
