#!/usr/bin/env python3
from std_srvs.srv import Trigger, SetBool
from std_msgs.msg import String as ROSString
from rcl_interfaces.srv import SetParametersAtomically
from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType
import argparse
import os
import sys
import termios
import tty
import threading
import subprocess
import signal
import select
from pathlib import Path
from faive_system.src.logger.upload_status import UploadMonitor
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.executors import ExternalShutdownException

from faive_system.src.common.enums import TeleopState, HandChirality

parser = argparse.ArgumentParser(description="A runner that coordinates the nodes with keyboard input")

parser.add_argument("--right_hand", action="store_true", help="If right part of the robot is used")
parser.add_argument("--left_hand", action="store_true", help="If left part of the robot is used")
parser.add_argument("--retargeter", action="store_true", help="If retargeter is used")
parser.add_argument("--teleop_pause_and_resume", action="store_true", help="Pause and resume teleop with Enter")
parser.add_argument("--teleop_back_to_init", action="store_true", help="Move to init pose with Enter")
parser.add_argument("--demo_logger", action="store_true", help="Trigger demo logger with Enter")
parser.add_argument("--dataset_label", default='', help="Display the dataset chosen by the recording launch")
parser.add_argument("--dataset_directory", default='', help="Recording folder for background-upload status")
parser.add_argument("--hf_repo", default='RWR-EVOLVE/rollout-videos')
parser.add_argument("--uploads_disabled", action='store_true')
parser.add_argument("--prompt_task_description", action="store_true", help="Prompt user to enter a task description")
parser.add_argument("--run_policy_inference", action="store_true", help="Trigger policy inference (e.g. for DAgger)")
parser.add_argument("--simple_recording", action="store_true", help="s: record/save, d: discard/delete last, n: add note, h: home, H: save home, r: restart arm, Enter: pause/resume")

args, unknown = parser.parse_known_args()

RIGHT_HAND = args.right_hand
LEFT_HAND = args.left_hand
TELEOP_PAUSE_AND_RESUME = args.teleop_pause_and_resume
TELEOP_BACK_TO_INIT = args.teleop_back_to_init
TELEOP_RETARGETER = args.retargeter
DEMO_LOGGER = args.demo_logger
PROMPT_TASK_DESCRIPTION = args.prompt_task_description
RUN_POLICY_INFERENCE = args.run_policy_inference
SIMPLE_RECORDING = args.simple_recording
SIMPLE_CONTROLS = SIMPLE_RECORDING or (TELEOP_PAUSE_AND_RESUME and not DEMO_LOGGER and not RUN_POLICY_INFERENCE)

print(
"#### A runner that coordinates the nodes with keyboard input ####"
"\nRIGHT_HAND", RIGHT_HAND,
"\nLEFT_HAND", LEFT_HAND,
"\nTELEOP_PAUSE_AND_RESUME", TELEOP_PAUSE_AND_RESUME,
"\nTELEOP_BACK_TO_INIT", TELEOP_BACK_TO_INIT,
"\nTELEOP_RETARGETER", TELEOP_RETARGETER,
"\nDEMO_LOGGER", DEMO_LOGGER,
"\nPROMPT_TASK_DESCRIPTION", PROMPT_TASK_DESCRIPTION,
"\nRUN_POLICY_INFERENCE", RUN_POLICY_INFERENCE,
)
if args.dataset_label:
    print(f'Dataset: {args.dataset_label}', flush=True)

task_description_topic = "/task_description"
model_inference_command_topic = "/model_inference_command"


class RunnerNode(Node):
    """
    A node that runs the teleop and demo logger in a loop, allowing the user to control the robot with keyboard input.
    """
    def __init__(self):
        super().__init__(f"runner_node")
        self.upload_monitor = (UploadMonitor(args.dataset_directory, args.hf_repo, not args.uploads_disabled)
                               if DEMO_LOGGER and args.dataset_directory else None)
        self.move2init_clients, self.pause_clients, self.resume_clients  = [], [], []
        self.restart_lock_clients = []
        self.home_clients, self.save_home_clients = [], []
        self.chiralities = [HandChirality.RIGHT if RIGHT_HAND else None, HandChirality.LEFT if LEFT_HAND else None]

        for chirality in self.chiralities:
            if chirality is not None:
                if TELEOP_BACK_TO_INIT:
                    self.move2init_clients.append(self.create_client(Trigger, f"/franka_teleop/{chirality}/move2init"))
                if TELEOP_PAUSE_AND_RESUME:
                    self.pause_clients.append(self.create_client(Trigger, f"/franka_teleop/{chirality}/pause"))
                    self.resume_clients.append(self.create_client(Trigger, f"/franka_teleop/{chirality}/resume"))
                    self.restart_lock_clients.append(self.create_client(SetBool, f"/franka_teleop/{chirality}/restart_lock"))
                    self.home_clients.append(self.create_client(Trigger, f"/franka_teleop/{chirality}/home"))
                    self.save_home_clients.append(self.create_client(Trigger, f"/franka_teleop/{chirality}/save_home"))
        if TELEOP_PAUSE_AND_RESUME and TELEOP_RETARGETER:
            self.retargeter_set_enable_clients = [
                self.create_client(SetBool, f"/{chirality}/retargeter/set_enabled")
                for chirality in self.chiralities
                if chirality is not None
            ]

        if DEMO_LOGGER:
            # create client for demo logger node
            self.start_recording_client = self.create_client(Trigger, "/demo_logger/start_recording")
            self.stop_recording_client = self.create_client(Trigger, "/demo_logger/stop_recording")
            self.save_recording_client = self.create_client(Trigger, "/demo_logger/save_recording")
            self.discard_recording_client = self.create_client(Trigger, "/demo_logger/discard_recording")
            self.delete_last_recording_client = self.create_client(Trigger, "/demo_logger/delete_last_recording")
            self.note_client = self.create_client(SetParametersAtomically, '/demo_logger/add_note')

        if PROMPT_TASK_DESCRIPTION:
            self.description_pub = self.create_publisher(ROSString, task_description_topic, 10)

        if RUN_POLICY_INFERENCE:
            self.get_logger().info(f"Model inference command topic: {model_inference_command_topic}")
            self.model_inference_cmd_pub = self.create_publisher(ROSString, model_inference_command_topic, 10)

    def loop_body(self):
        if SIMPLE_CONTROLS:
            self.simple_recording_loop()
            return
        if TELEOP_BACK_TO_INIT:
            answer = None
            while answer not in ['y', 'n', '']:
                answer = input("Move to init pose? ([y]/n): ").lower().strip()
            if answer in ['y', '']:
                for move2init_client in self.move2init_clients:
                    move2init_client.call(Trigger.Request())

        if DEMO_LOGGER and PROMPT_TASK_DESCRIPTION:
            task_description = input("Enter a description for the task: ")
            self.get_logger().info(f"Task description published: {task_description}")


        if RUN_POLICY_INFERENCE:
            input("Press Enter to run policy inference...")
            if TELEOP_PAUSE_AND_RESUME:
                for pause_client in self.pause_clients:
                    pause_client.call(Trigger.Request())
                if TELEOP_RETARGETER:
                    for retargeter_client in self.retargeter_set_enable_clients:
                        retargeter_client.call(SetBool.Request(data=False))
            self.model_inference_cmd_pub.publish(ROSString(data="start"))
            self.get_logger().info("Model inference command published.")

            input("Press Enter to stop policy inference")
            self.model_inference_cmd_pub.publish(ROSString(data="stop"))

        if TELEOP_PAUSE_AND_RESUME:
            input("Press Enter to start teleop...")
            for resume_client in self.resume_clients:
                resume_client.call(Trigger.Request())
            if TELEOP_RETARGETER:
                for retargeter_client in self.retargeter_set_enable_clients:
                    retargeter_client.call(SetBool.Request(data=True))

        if DEMO_LOGGER:
            input("Press Enter to start recording...")
            self.start_recording_client.call(Trigger.Request())

            if PROMPT_TASK_DESCRIPTION:
                msg = ROSString()
                msg.data = task_description
                self.description_pub.publish(msg)

        input("Press Enter to stop and pause teleop...")
        if DEMO_LOGGER:
            self.stop_recording_client.call(Trigger.Request())

        if TELEOP_PAUSE_AND_RESUME:
            for pause_client in self.pause_clients:
                pause_client.call(Trigger.Request())
            if TELEOP_RETARGETER:
                for retargeter_client in self.retargeter_set_enable_clients:
                    retargeter_client.call(SetBool.Request(data=False))
        

        if DEMO_LOGGER:
            # Create a publisher for the task description topic
            # Ask to save or discard
            answer = None
            while answer not in ['y', 'n', '']:
                answer = input("Save recording? ([y]/n): ").lower().strip()
            if answer in ['y', '']:
                self.save_recording_client.call(Trigger.Request())
                self.get_logger().info("Recording saved.")
            else:
                self.get_logger().info("Recording discarded")

    def checked_call(self, client, request):
        """Do not advance the keyboard state when a service rejects an action."""
        if not client.wait_for_service(timeout_sec=2.0):
            self.get_logger().error(f"Service unavailable: {client.srv_name}")
            return False
        future = client.call_async(request)
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        if not done.wait(120.0):
            # The request may still complete: exit the controls rather than
            # accepting another start/delete with an unknown logger state.
            raise RuntimeError(f"Timed out waiting for {client.srv_name}; check the logger before restarting.")
        response = future.result()
        if response is None:
            raise RuntimeError(f"No response from {client.srv_name}")
        if hasattr(response, 'result'):
            success, message = response.result.successful, response.result.reason
        else:
            success, message = response.success, response.message
        if message:
            print(message, flush=True)
        elif not success:
            print(f"Request rejected by {client.srv_name}; check that node's logs.", flush=True)
        return success

    def set_simple_teleop(self, enabled):
        clients = self.resume_clients if enabled else self.pause_clients
        ok = True
        for client in clients:
            ok = self.checked_call(client, Trigger.Request()) and ok
        if TELEOP_RETARGETER:
            for client in self.retargeter_set_enable_clients:
                ok = self.checked_call(client, SetBool.Request(data=enabled and ok)) and ok
        if enabled and not ok:
            for client in self.pause_clients:
                self.checked_call(client, Trigger.Request())
        if not enabled and not ok:
            raise RuntimeError("Could not confirm teleop pause. Check the controller before continuing.")
        self.teleop_running = enabled and ok
        return ok

    def save_simple_episode(self):
        if self.recording:
            if not self.checked_call(self.stop_recording_client, Trigger.Request()):
                return False
            self.recording = False
            self.pending_save = True
        if self.pending_save:
            print("Queuing episode for background saving...", flush=True)
            if not self.checked_call(self.save_recording_client, Trigger.Request()):
                print("Not saved. Press s to retry or d to discard the pending episode.", flush=True)
                return False
            self.pending_save = False
        return True

    def restart_arm(self):
        if not RIGHT_HAND or LEFT_HAND or RUN_POLICY_INFERENCE or not TELEOP_PAUSE_AND_RESUME:
            print("Arm restart requires right-arm teleop without policy inference.", flush=True)
            return
        script = next((p / 'restart_arm.sh' for p in Path(__file__).resolve().parents
                       if (p / 'restart_arm.sh').is_file()), None)
        if script is None:
            print("Cannot find restart_arm.sh in the workspace.", flush=True)
            return
        self.set_simple_teleop(False)
        if not self.save_simple_episode():
            print("Restart cancelled: save with s or discard with d, then press r again.", flush=True)
            return
        if not self.restart_lock_clients:
            print("Restart refused: no arm interlock client.", flush=True)
            return
        for client in self.restart_lock_clients:
            if not self.checked_call(client, SetBool.Request(data=True)):
                print("Restart cancelled: could not lock arm commands.", flush=True)
                return
        print("Restarting arm controller; teleop stays paused. Please wait...", flush=True)
        try:
            with subprocess.Popen(['bash', str(script), '--teleop-paused'],
                                  stdin=subprocess.DEVNULL, start_new_session=True) as process:
                try:
                    returncode = process.wait(timeout=180)
                except BaseException:
                    # Terminate the local shell and SSH together, including on Ctrl+C.
                    # The remote result is unknown, so never release the restart lock.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    raise
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"Restart failed: {exc}. Arm commands remain locked; press r to retry.", flush=True)
            return
        if returncode != 0:
            print("Restart failed. Arm commands remain locked; fix the reported issue and press r to retry.", flush=True)
            return
        for client in self.restart_lock_clients:
            if not self.checked_call(client, SetBool.Request(data=False)):
                print("Could not release restart lock. Remain paused and press r to retry.", flush=True)
                return
        print("Arm restarted. Teleop is PAUSED. Press Enter to recalibrate and resume; s starts a new recording.", flush=True)

    def add_episode_note(self):
        if not DEMO_LOGGER:
            print('Notes require the recording logger.', flush=True)
            return
        self.set_simple_teleop(False)
        if not self.save_simple_episode():
            return
        # cbreak is appropriate for single-key controls; restore normal echo and
        # line editing for free text, then reliably restore controls on cancellation.
        fd = sys.stdin.fileno()
        current = termios.tcgetattr(fd)
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, self._normal_terminal)
            note = input('Note for the latest episode (blank cancels): ').strip()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, current)
        if not note:
            print('Note cancelled. Teleop remains paused.', flush=True)
            return
        request = SetParametersAtomically.Request(parameters=[Parameter(
            name='note', value=ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=note))])
        if not self.checked_call(self.note_client, request):
            print(f'Unsaved note (copy or retry with n): {note}', flush=True)

    def handle_recording_key(self, key):
        if key.lower() == 'n':
            self.add_episode_note()
        elif key in ('h', 'H'):
            self.set_simple_teleop(False)
            if self.save_simple_episode():
                clients = self.save_home_clients if key == 'H' else self.home_clients
                for client in clients:
                    if not self.checked_call(client, Trigger.Request()):
                        break
        elif key.lower() == 'r':
            self.restart_arm()
        elif key.lower() == 's':
            if not DEMO_LOGGER:
                print("Recording is not available here: this launch has no logger (teleop_rokoko.launch.py is "
                      "teleop only). Record with: ros2 launch experiments record_demonstration.launch.py", flush=True)
                return
            if self.recording or self.pending_save:
                self.save_simple_episode()
            elif not self.teleop_running:
                print("Resume teleop with Enter before starting a recording.", flush=True)
            elif self.checked_call(self.start_recording_client, Trigger.Request()):
                self.recording = True
        elif key.lower() == 'd':
            if not DEMO_LOGGER:
                print("Nothing to discard: this launch does not record.", flush=True)
                return
            if self.recording or self.pending_save:
                if self.checked_call(self.discard_recording_client, Trigger.Request()):
                    self.recording = False
                    self.pending_save = False
            else:
                self.checked_call(self.delete_last_recording_client, Trigger.Request())
        elif key in ('\r', '\n'):
            if self.teleop_running:
                # Pause robot commands before potentially slow HDF5 conversion.
                self.set_simple_teleop(False)
                self.save_simple_episode()
            else:
                self.set_simple_teleop(True)
        else:
            return
        self.print_recording_status()

    def print_recording_status(self):
        state = 'RUNNING' if self.recording else ('UNSAVED' if self.pending_save else 'STOPPED')
        teleop = 'RUNNING' if self.teleop_running else 'PAUSED'
        if not DEMO_LOGGER:
            print(f"Teleop {teleop} (no recording in this launch) | h: go home | H: save home | r: restart arm | Enter: pause/resume", flush=True)
            return
        print(f"Teleop {teleop} | Recording {state} | s: start/save | d: discard current/delete last saved | n: add note | h: go home | H: save home | r: restart arm | Enter: pause/resume", flush=True)
        if getattr(self, 'upload_monitor', None) is not None:
            print(self.upload_monitor.text, flush=True)

    def simple_recording_loop(self):
        if not sys.stdin.isatty():
            raise RuntimeError("Simple recording requires an interactive terminal.")
        self.recording = False
        self.pending_save = False
        self.teleop_running = False
        fd = sys.stdin.fileno()
        previous_terminal = termios.tcgetattr(fd)
        self._normal_terminal = previous_terminal
        try:
            if TELEOP_BACK_TO_INIT:
                answer = None
                while answer not in ('', 'y', 'n'):
                    answer = input("Move to init pose? ([y]/n, r: restart arm): ").strip().lower()
                    if answer == 'r':
                        self.restart_arm()
                if answer != 'n':
                    for client in self.move2init_clients:
                        if not self.checked_call(client, Trigger.Request()):
                            print("Could not move to init pose. Controls remain available; r restarts the arm.", flush=True)
            print("Press Enter to start teleop, or r to restart the arm.", flush=True)
            tty.setcbreak(fd)
            self.print_recording_status()
            last_upload_status = self.upload_monitor.text if self.upload_monitor is not None else None
            while rclpy.ok():
                # Rendering happens only between key actions: progress never
                # interrupts note entry, and filesystem polling is off-thread.
                if self.upload_monitor is not None and self.upload_monitor.text != last_upload_status:
                    last_upload_status = self.upload_monitor.text
                    print(last_upload_status, flush=True)
                if not select.select([fd], [], [], 1.0)[0]:
                    continue
                key = os.read(fd, 1).decode(errors='ignore')
                if not key or key == '\x04':
                    break
                self.handle_recording_key(key)
                # Ignore key repeats or keys typed while a service/save was busy.
                termios.tcflush(fd, termios.TCIFLUSH)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, previous_terminal)
            if rclpy.ok():
                self.set_simple_teleop(False)
                if self.recording:
                    self.checked_call(self.stop_recording_client, Trigger.Request())
                    print("Unfinished episode kept as a raw rosbag; save/recover it before starting another recording.", flush=True)
                

def main():    
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO if SIMPLE_CONTROLS else SignalHandlerOptions.ALL)
    runner_node = RunnerNode()

    # Leave SIGINT to the keyboard thread, so it can pause teleop and close
    # the active recording before shutting down the ROS executor.
    def spin():
        try:
            rclpy.spin(runner_node)
        except ExternalShutdownException:
            pass
    spin_thread = threading.Thread(target=spin, daemon=True)
    spin_thread.start()
    try:
        while rclpy.ok():
            runner_node.loop_body()
            if SIMPLE_CONTROLS:
                break
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        if runner_node.upload_monitor is not None:
            runner_node.upload_monitor.close()
        rclpy.try_shutdown()
        spin_thread.join(timeout=2.0)
        runner_node.destroy_node()

if __name__ == "__main__":
    main()
