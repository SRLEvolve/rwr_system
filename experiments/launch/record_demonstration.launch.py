from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, ExecuteProcess
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import os
from pathlib import Path
from faive_system.experiments.dataset_labels import select_dataset_label
from ament_index_python.packages import get_package_share_directory

# Record imitation learning demonstrations: cameras, ORCA v2 hand + retargeter, Rokoko glove,
# Franka arm teleop, logger, and the keyboard_runner terminal to start/stop the recordings.
# Override oakd_config, logger_config, or dataset_name for other setups.


def _orcahand_v2_robot_description(hand_chirality, hand_model="orcahand_v2"):
    """Render the URDF of hand_model (orcahand_v2 or orcahand_v2_nomid) in-memory from the xacro."""
    xacro_path = os.path.join(
        get_package_share_directory("viz"),
        "models", hand_model, f"{hand_model}.urdf.xacro",
    )
    return ParameterValue(
        Command(['xacro ', xacro_path, ' hand_chirality:=', hand_chirality]),
        value_type=str,
    )


def spawn_hand_nodes(hand_chirality, hand_model="orcahand_v2"):
    """Spawn the ORCA v2 hand controller and the retargeter for one side."""
    hand_name = "orcahand_v2"  # hardware config of the hand controller (same motors for every hand_model)
    # retargeter model and configs
    hand_scheme_filepath = os.path.join(get_package_share_directory("viz"), "models", hand_model, f"scheme_{hand_model}.yaml")
    mano_adjustments_filepath = os.path.join(get_package_share_directory("experiments"), "cfgs", "retargeter", f"mano_adjustment_{hand_model}.yaml")
    retargeter_cfg_filepath = os.path.join(get_package_share_directory("experiments"), "cfgs", "retargeter", f"retargeter_cfgs_{hand_model}.yaml")

    # HAND CONTROLLER NODE
    hand_controller_node = Node(
        package="hand_control",
        executable="hand_control_node.py",
        name="hand_controller_node",
        output="screen",
        namespace=hand_chirality,
        parameters=[
            {
                "hand_controller/hand_name": "orca_v2",
                "hand_controller/hand_chirality": hand_chirality,
                "hand_controller/hand_cfg_name": hand_name,
                "hand_controller/calibrate": False,
            }
        ],
    )

    retargeter_node = Node(
        package="retargeter",
        executable="retargeter_node.py",
        name="retargeter_node",
        output="screen",
        namespace=hand_chirality,
        parameters=[{
            "retarget/hand_scheme": hand_scheme_filepath,
            "retarget/hand_chirality": hand_chirality,
            "retarget/mano_adjustments": mano_adjustments_filepath,
            "retarget/retargeter_cfg": retargeter_cfg_filepath,
            "enable_at_start": False,
            "robot_description": _orcahand_v2_robot_description(hand_chirality, hand_model),
        }],
    )
    return [hand_controller_node, retargeter_node]


def launch_setup(context, *args, **kwargs):
    storage_base = str(Path(LaunchConfiguration('storage_base_path').perform(context)).expanduser().resolve())
    dataset_name = select_dataset_label(
        storage_base, LaunchConfiguration('dataset_name').perform(context),
        prompt=LaunchConfiguration('prompt_dataset').perform(context).lower() == 'true')
    oakd_config = LaunchConfiguration("oakd_config").perform(context)
    zed_config = LaunchConfiguration("zed_config").perform(context)
    enable_hand_controller = LaunchConfiguration("enable_hand_controller").perform(context).lower() == "true"
    enable_keyboard_runner = LaunchConfiguration("enable_keyboard_runner").perform(context).lower() == "true"
    # the ORCA v2 hand is right-handed only (src/hand_control/orca/configs/orcahand_v2/right)
    LEFT_SIDE = False
    RIGHT_SIDE = True

    camera_nodes = []

    if oakd_config:
        camera_nodes.append(Node(
            package="ingress",
            executable="oakd_node.py",
            name="oakd_node",
            output="log",
            parameters=[{
                "config_file": oakd_config,
            }],
        ))

    if zed_config:
        camera_nodes.append(Node(
            package="ingress",
            executable="zed_node.py",
            name="zed_node",
            output="screen",
            parameters=[{
                "config_file": zed_config,
            }],

        ))

    rokoko_node = Node(
        package="ingress",
        executable="rokoko_node.py",
        name="rokoko_node",
        output="screen",
        parameters=[
            {"rokoko_tracker/ip": "0.0.0.0"},
            {"rokoko_tracker/port": 14043},
            {"rokoko_tracker/use_coil": True},
            {"rokoko_tracker/enable_left": LEFT_SIDE},
            {"rokoko_tracker/enable_right": RIGHT_SIDE},
        ],
    )

    logger_node = Node(
        package="logger",
        executable="logger_node.py",
        name="logger_node",
        output="screen",
        parameters=[
            {
            "topics_and_types_path": LaunchConfiguration("logger_config"),
            "storage_base_path": storage_base,
            "data_name": ParameterValue(dataset_name, value_type=str),
            "hf_repo": LaunchConfiguration("hf_repo"),
            }
        ],
    )
    # move the arm
    arm_teleop_node = Node(
        package="experiments",
        executable="run_teleop_rokoko.py",
        name="arm_teleop_node",
        output="log",
        parameters=[
            {"enable_left": LEFT_SIDE},
            {"enable_right": RIGHT_SIDE},
            {"interactive": False},
            {"coil_yaw_deg": float(LaunchConfiguration("coil_yaw_deg").perform(context))},
            {"rotation_flip_axes": LaunchConfiguration("rotation_flip_axes").perform(context)},
        ],
    )

    keyboard_ctrl = Node(
            package='experiments',
            executable='keyboard_runner.py',
            name='keyboard_runner_node',
            # Arguments are passed as a list of strings
            arguments=[
                '--retargeter',
                '--teleop_pause_and_resume',
                '--teleop_back_to_init',
                '--demo_logger',
                '--dataset_label', dataset_name,
                '--dataset_directory', os.path.join(storage_base, dataset_name),
                '--hf_repo', LaunchConfiguration('hf_repo').perform(context),
            ] + ([] if LaunchConfiguration('hf_upload').perform(context).lower() == 'true' else ['--uploads_disabled']) \
              + (['--simple_recording'] if LaunchConfiguration("simple_recording").perform(context).lower() == "true" else [])
              + (['--right_hand'] if RIGHT_SIDE else []) + (['--left_hand'] if LEFT_SIDE else []),
            prefix='gnome-terminal  --' ,
            output='screen'
        )

    hand_nodes = spawn_hand_nodes("right", LaunchConfiguration("hand_model").perform(context)) if RIGHT_SIDE else []
    if not enable_hand_controller:
        hand_nodes = hand_nodes[1:]
    upload_workers = []
    if LaunchConfiguration("hf_upload").perform(context).lower() == "true":
        from ament_index_python.packages import get_package_prefix
        import sys
        worker = os.path.join(get_package_prefix("logger"), "lib", "logger", "upload_rollout_videos.py")
        directory = os.path.join(storage_base, dataset_name)
        upload_workers.append(ExecuteProcess(
            cmd=["nice", "-n", "10", sys.executable, worker, "--directory", directory,
                 "--repo", LaunchConfiguration("hf_repo").perform(context),
                 "--crf", LaunchConfiguration("hf_video_crf").perform(context)] +
                (["--include-existing"] if LaunchConfiguration("hf_include_existing").perform(context).lower() == "true" else []) +
                # delete the local episode once everything is confirmed on HF (after a grace period for n/d)
                (["--delete-after-upload"] if LaunchConfiguration("hf_delete_after_upload").perform(context).lower() == "true" else []),
            output="screen",
        ))
    return camera_nodes + hand_nodes + [rokoko_node, logger_node, arm_teleop_node] + upload_workers + (
        [keyboard_ctrl] if enable_keyboard_runner else []
    )


def generate_launch_description():
    share = get_package_share_directory("experiments")
    defaults = {
        "oakd_config": os.path.join(share, "cfgs", "cams", "cube_sorting_task.yaml"),
        "zed_config": "",
        "logger_config": os.path.join(share, "cfgs", "logger", "datacollection_right.yaml"),
        "storage_base_path": "tmp",
        "dataset_name": "cube_sorting",
        "prompt_dataset": "true",
        "enable_hand_controller": "true",
        "enable_keyboard_runner": "true",
        "simple_recording": "true",
        "hf_upload": "true",
        "hf_repo": "RWR-EVOLVE/rollout-videos",
        "hf_video_crf": "23",
        "hf_include_existing": "true",
        "hf_delete_after_upload": "true",
        # Teleop mapping for our station (upstream: "0.0" and ""): hand translation rotated 180 deg about
        # world z, wrist rotation change about world x and y (roll, pitch) inverted (measured 2026-11-18).
        "coil_yaw_deg": "180.0",
        "rotation_flip_axes": "roll,pitch",
        # retargeter model: orcahand_v2, or orcahand_v2_nomid (no middle finger). The hand controller always uses orcahand_v2.
        "hand_model": "orcahand_v2",
    }
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()],
        OpaqueFunction(function=launch_setup),
    ])
