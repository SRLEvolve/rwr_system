#!/usr/bin/env python3

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
import rosbag2_py
from std_msgs.msg import Float32MultiArray, String
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from faive_system.src.logger.save_recordings import SaveQueue
from rclpy.serialization import serialize_message
from pathlib import Path
from datetime import datetime
from std_srvs.srv import Trigger
from rcl_interfaces.srv import SetParametersAtomically
from rcl_interfaces.msg import ParameterType
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
import threading
import importlib
import yaml
import json

def _import_msg_class(type_name: str):
    """
    Turn 'geometry_msgs.msg.PoseStamped' into the actual Python class.
    """
    try:
        module_name, class_name = type_name.rsplit(".", 1)
    except ValueError as exc:
        raise ValueError(f"Malformed message type '{type_name}'") from exc

    module = importlib.import_module(module_name)
    if not hasattr(module, class_name):
        raise ValueError(f"Module '{module_name}' does not have class '{class_name}'")
    return getattr(module, class_name)


class DemoLogger(Node):
    def __init__(self):
        super().__init__('demo_logger')
        
        self.declare_parameter("topics_and_types_path", rclpy.Parameter.Type.STRING)
        self.declare_parameter("storage_base_path", rclpy.Parameter.Type.STRING)
        self.declare_parameter("data_name", rclpy.Parameter.Type.STRING)
        self.declare_parameter("hf_repo", "RWR-EVOLVE/rollout-videos")

        self.topics_and_types_path = Path(self.get_parameter("topics_and_types_path").value)
        self.base_path = Path(self.get_parameter("storage_base_path").value)
        self.data_name = self.get_parameter("data_name").value

        if self.data_name is None: # use current time as default name
            self.data_name = datetime.now().strftime("unnamed_%Y%m%d_%H%M%S")

        if not self.topics_and_types_path.exists():
            self.get_logger().error("No topics and types path provided. Please set 'topics_and_types_path' parameter.")
            raise ValueError("No topics and types path provided.")
        self.topics_and_types = yaml.safe_load(self.topics_and_types_path.read_text())['topics_and_types']
        assert isinstance(self.topics_and_types, dict), "topics_and_types should be a dictionary mapping topic names to types."
        # Convert topic names to actual message classes
        self.topics_and_types = {
            topic: (type_name,_import_msg_class(type_name)) for topic, type_name in self.topics_and_types.items()
        }

        self.writer = None
        self.file_operation_lock = threading.Lock() # prevents "start_recording" and "stop_recording" from being called at the same time
        self.logger_state = "idle" # "recording" or "processing"
        self.last_saved_episode = None
        self.save_failed = False
        
        # Ensure the base directory exists
        if not self.base_path.exists():
            self.base_path.mkdir(parents=True, exist_ok=True)
            self.get_logger().info(f"Base directory '{self.base_path}' created.")
        else:
            self.get_logger().info(f"Using existing base directory '{self.base_path}'.")

        if self.data_name is None:
            self.data_name = input("Enter the task name (this will be the output folder): ")
        
        self.task_folder = self.base_path / self.data_name
        self.task_folder_bag = self.task_folder / "rosbag2"
        # Create the task directory if it doesn't exist
        if not self.task_folder.exists():
            self.task_folder.mkdir(parents=True, exist_ok=True)
            self.get_logger().info(f"Directory '{self.task_folder}' created.")
        else:
            self.get_logger().info(f"Directory '{self.task_folder}' already exists.")

        self.save_queue = SaveQueue(self.task_folder.resolve())
        self._save_status_seen = {}
        self.save_status_timer = self.create_timer(2.0, self.poll_save_queue)
        self.poll_save_queue()


        self.move2init_service = self.create_service(
            Trigger, 
            f"/demo_logger/start_recording",   # service name
            self.start_recording_cb
        )
        self.pause_service = self.create_service(
            Trigger, 
            f"/demo_logger/stop_recording",   # service name
            self.stop_recording_cb
        )
        self.resume_service = self.create_service(
            Trigger,
            f"/demo_logger/save_recording",  # service name
            self.save_recording_cb
        )
        self.discard_service = self.create_service(
            Trigger, "/demo_logger/discard_recording", self.discard_recording_cb
        )
        self.delete_last_service = self.create_service(
            Trigger, "/demo_logger/delete_last_recording", self.delete_last_recording_cb
        )
        self.note_service = self.create_service(
            SetParametersAtomically, '/demo_logger/add_note', self.add_note_cb)

    def add_note_cb(self, request, response):
        response.result.successful = False
        if self.logger_state != 'idle' or self.task_folder_bag.exists():
            response.result.reason = 'Stop and queue the active recording before adding a note.'
            return response
        if self.last_saved_episode is None:
            response.result.reason = 'No episode saved or queued in this session yet.'
            return response
        if len(request.parameters) != 1 or request.parameters[0].name != 'note' or request.parameters[0].value.type != ParameterType.PARAMETER_STRING:
            response.result.reason = 'Expected one string parameter named note.'
            return response
        try:
            path = self.save_queue.add_note(self.last_saved_episode, request.parameters[0].value.string_value)
            response.result.successful = True
            response.result.reason = f'Note saved for {self.last_saved_episode.name}; HF sync is automatic ({path.name}).'
        except (OSError, ValueError) as exc:
            response.result.reason = f'Note not saved: {exc}'
        return response

    def start_recording_cb(self, request, response): 
        if self.save_failed:
            response.success = False
            response.message = "Previous save failed. Retry saving or explicitly discard it first."
            return response
        if self.logger_state == "recording":
            self.get_logger().warn("Already recording. Please stop the current recording first.")
            response.success = False
            return response
        if self.logger_state == "processing":
            self.get_logger().warn("Currently processing. Please stop the current recording first.")
            response.success = False
            return response
        
        if self.task_folder_bag.exists():
            response.success = False
            response.message = "An unsaved raw recording exists. Save or discard it before starting another."
            return response
        # folder inside the task folder
        try:
            self.start_recording(self.task_folder_bag)
            response.success = self.logger_state == "recording"
        except Exception as exc:
            self.stop_recording()
            response.success = False
            response.message = f"Could not start recording: {exc}"
        return response

    def stop_recording_cb(self, request, response): 
        if self.logger_state == "recording":
            self.stop_recording()
            response.success = True
        else:
            self.get_logger().warn("No active recording to stop.")
            response.success = False
            return response
        return response

    def save_recording_cb(self, request, response): 
        if self.logger_state == "recording":
            self.get_logger().warn("Stop the recording before saving.")
            response.success = False
            return response
        
        if not self.task_folder_bag.exists():
            self.get_logger().warn(f"No recording found in '{self.task_folder_bag}'.")
            response.success = False
            return response
        
        try:
            with self.file_operation_lock:
                h5_filepath = self.save_queue.enqueue(self.task_folder_bag)
            self.last_saved_episode = h5_filepath  # latest accepted save, even while queued
            self.save_failed = False
            response.success = True
            response.message = f"Queued {h5_filepath.name} for background saving. Ready for the next recording."
            self.get_logger().info(response.message)
        except Exception as exc:
            self.save_failed = True
            response.success = False
            response.message = f"Save failed; raw recording preserved at {self.task_folder_bag}: {exc}"
            self.get_logger().error(response.message)
        finally:
            self.logger_state = "idle"
        if response.success:
            self.poll_save_queue()
        return response

    def poll_save_queue(self):
        try:
            if any(p.is_dir() for p in self.save_queue.root.iterdir()):
                self.save_queue.start_worker()
            for path in self.save_queue.root.glob('*.json'):
                text = path.read_text()
                if self._save_status_seen.get(path.name) == text:
                    continue
                self._save_status_seen[path.name] = text
                status = json.loads(text)
                message = f"Background save {path.stem}: {status['state']} — {status['message']}"
                if status['state'] == 'failed':
                    self.get_logger().error(message)
                else:
                    self.get_logger().info(message)
        except Exception as exc:
            self.get_logger().error(f"Background save worker unavailable; queued bags are retained: {exc}")

    def discard_recording_cb(self, request, response):
        if self.logger_state == "processing":
            response.success = False
            response.message = "Wait for saving to finish."
            return response
        if self.logger_state == "recording":
            self.stop_recording()
        try:
            self.delete_recording(self.task_folder_bag)
            self.save_failed = False
            response.success = True
            response.message = "Current recording discarded."
        except OSError as exc:
            response.success = False
            response.message = str(exc)
        return response

    def delete_last_recording_cb(self, request, response):
        if self.logger_state != "idle":
            response.success = False
            response.message = "Stop recording and wait for saving before deleting."
            return response
        path = self.last_saved_episode
        if path is None:
            response.success = False
            response.message = "No last saved episode to delete in this logger session."
            return response
        try:
            repo = self.get_parameter("hf_repo").value
            self.save_queue.discard(path, repo)
        except OSError as exc:
            response.success = False
            response.message = f"Could not delete {path}: {exc}"
            return response
        self.last_saved_episode = None
        response.success = True
        response.message = (f"Deleted/cancelled {path}. Hugging Face deletion queued for {repo}; "
                            "the upload worker will confirm completion or retry. Waiting for a new recording.")
        self.get_logger().info(response.message)
        return response


    def start_recording(self, task_folder_bag):
        if not self.topics_and_types:
            self.get_logger().error("No topics specified to record. Check the configuration file.")
            return
        
        self.subscribers = []
        with self.file_operation_lock:
            self.logger_state = "recording"
            # Set up rosbag2 writer
            storage_options = rosbag2_py.StorageOptions(uri=str(task_folder_bag), storage_id="sqlite3")
            converter_options = rosbag2_py.ConverterOptions(
                input_serialization_format="cdr", output_serialization_format="cdr"
            )

            self.writer = rosbag2_py.SequentialWriter()
            self.writer.open(storage_options, converter_options)

        # Add topics to be recorded
        self.subscribers = []
        for topic_id, (topic_name, (topic_type_name, topic_type)) in enumerate(self.topics_and_types.items(), 1):
            
            # Create topic metadata for rosbag
            metadata = dict(
                name=topic_name,
                type=topic_type_name.replace(".msg.", "/msg/"),
                serialization_format="cdr"
            )
            try:
                topic_metadata = rosbag2_py.TopicMetadata(id=topic_id, **metadata)
            except TypeError:  # Humble's constructor has no id argument.
                topic_metadata = rosbag2_py.TopicMetadata(**metadata)
            self.writer.create_topic(topic_metadata)

            # Subscribe and add callback to write messages
            qos_profile = QoSProfile(depth=10)
            if topic_type is Image:
                qos_profile.reliability = ReliabilityPolicy.BEST_EFFORT
            elif any(key in topic_name for key in ("intrinsics", "extrinsics", "projection")):
                qos_profile.durability = DurabilityPolicy.TRANSIENT_LOCAL
            
            self.subscribers.append(
                self.create_subscription(
                    topic_type,
                    topic_name,
                    lambda msg, topic_name=topic_name: self.writer.write(
                        topic_name, serialize_message(msg), self.get_clock().now().nanoseconds
                    ),
                    qos_profile,
                )
            )

        self.get_logger().info(f"Recording started for task '{self.data_name}' with topics: {self.topics_and_types.keys()} at {task_folder_bag}")

    def stop_recording(self):
        if self.writer:
            self.writer = None
            for sub in self.subscribers:
                self.destroy_subscription(sub)
            self.get_logger().info("Stopped recording.")
        else:
            self.get_logger().warn("No active recording to stop.")
        self.logger_state = "idle"

    def delete_recording(self, task_folder_bag):
        # Delete all files in the task folder after converting
        with self.file_operation_lock:
            if self.logger_state == "recording":
                return False

            if task_folder_bag.exists():
                for file in task_folder_bag.iterdir():
                    file.unlink()
            # delete the folder
                task_folder_bag.rmdir()
            self.get_logger().info(f"Recording deleted from folder: {task_folder_bag}")
        return True



def main(args=None):
    # Initialize ROS and create DemoLogger instance
    rclpy.init(args=args)
    demo_logger = DemoLogger()
    try:
        rclpy.spin(demo_logger)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if demo_logger.writer is not None:
            demo_logger.stop_recording()
        demo_logger.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
