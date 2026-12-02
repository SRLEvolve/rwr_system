#!/usr/bin/env python3
"""Keyboard control for policy deployment (opened by run_policy_inference.launch.py, or: ros2 run experiments
policy_runner.py). Single keys, no Enter needed except to start/stop:

    Enter   start the policy / stop it
    s       save the stopped run (kept on the laptop; move it to Brev with tools/station.sh to-brev)
    d       discard: the stopped (or running) run is deleted from disk at once;
            when idle: delete the last saved run of this session (local + Hugging Face, asks first)
    i       move the arm to the init pose (needs allow_arm_init:=true)
    q       quit this window (the policy node keeps running)

After every stop you must save or discard before the policy can start again.
"""
import json
import select
import sys
import termios
import threading
import tty

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

HELP = "Enter start/stop | s save | d discard | i init arm | q quit"


class PolicyRunner(Node):
    def __init__(self):
        super().__init__("policy_runner")
        self.cmd = self.create_publisher(String, "/model_inference_command", 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state = {"state": "unknown", "detail": "Waiting for the policy node (model still loading?)"}
        self.lock = threading.Lock()
        self.create_subscription(String, "/policy_inference/state", self.on_state, latched)

    def on_state(self, msg):
        try:
            state = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        with self.lock:
            changed = state != self.state
            self.state = state
        if changed:
            show(state)

    def send(self, command):
        self.cmd.publish(String(data=command))


def show(state):
    marker = {"running": ">>", "pending": "??", "idle": "--"}.get(state.get("state"), "..")
    line = f"\r\033[K{marker} {state.get('detail', '')}"
    if state.get("state") == "pending":
        line += "   ->  s = save, d = discard"
    elif not state.get("recording", True):
        line += "   (recording off)"
    print(line + "\n" + HELP, flush=True)


def ask(fd, question):
    print(f"\r\033[K{question} [y/N] ", end="", flush=True)
    answer = sys.stdin.read(1).lower()
    print(answer, flush=True)
    return answer == "y"


def main():
    rclpy.init()
    node = PolicyRunner()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print(__doc__.split("\n\n")[1], flush=True)
    show(node.state)
    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while rclpy.ok():
            if not select.select([fd], [], [], 0.5)[0]:
                continue
            key = sys.stdin.read(1)
            with node.lock:
                state = node.state.get("state")
            if key in ("\n", "\r"):
                if state == "running":
                    node.send("stop")
                elif state == "pending":
                    print("\r\033[KSave (s) or discard (d) the last run first.", flush=True)
                else:
                    node.send("start")
            elif key == "s":
                node.send("save")
            elif key == "d":
                if state in ("running", "pending"):
                    node.send("discard")
                elif ask(fd, "Delete the LAST SAVED run of this session (laptop and Hugging Face)?"):
                    node.send("discard")
            elif key == "i":
                node.send("init_arm")
            elif key == "q":
                if state == "running" and not ask(fd, "The policy is running. Stop it and quit?"):
                    continue
                if state == "running":
                    node.send("stop")
                break
            termios.tcflush(fd, termios.TCIFLUSH)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
