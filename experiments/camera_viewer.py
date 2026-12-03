#!/usr/bin/env python3
"""Show the live camera feeds in one tiled OpenCV window.

By default it finds every sensor_msgs/Image topic ending in /color (e.g. /oakd_front_view/color,
/oakd_wrist_view/color) and keeps looking for new ones, so it works with any camera config.
It only subscribes, so it does not change what the logger records.

ros2 run experiments camera_viewer.py
ros2 run experiments camera_viewer.py --ros-args -p topics:="['/oakd_front_view/color']"
"""
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image

# matches the OAK-D publisher, which is best effort
SENSOR_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST, durability=DurabilityPolicy.VOLATILE)
STALE_AFTER_S = 1.0


def image_to_bgr(msg):
    """Convert an Image message to a BGR array without cv_bridge (its OpenCV can differ from pip's)."""
    channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}.get(msg.encoding)
    if channels is None:
        return None
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    img = rows[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
    if msg.encoding == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if msg.encoding == "bgra8":
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if msg.encoding == "rgba8":
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if msg.encoding == "mono8":
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


class CameraViewer(Node):
    def __init__(self):
        super().__init__("camera_viewer")
        self.declare_parameter("topics", [""])
        self.declare_parameter("tile_height", 360)
        self.declare_parameter("window_name", "Cameras")
        self.fixed_topics = [t for t in self.get_parameter("topics").value if t]
        self.tile_height = int(self.get_parameter("tile_height").value)
        self.window_name = self.get_parameter("window_name").value
        # topic -> {"img", "stamp", "times"}
        self.feeds = {}
        self.subs = {}
        for topic in self.fixed_topics:
            self.subscribe(topic)
        if not self.fixed_topics:
            self.discover()
            self.create_timer(2.0, self.discover)

    def subscribe(self, topic):
        self.feeds[topic] = {"img": None, "stamp": 0.0, "times": []}
        self.subs[topic] = self.create_subscription(
            Image, topic, lambda msg, t=topic: self.on_image(t, msg), SENSOR_QOS)
        self.get_logger().info(f"Showing {topic}")

    def discover(self):
        for name, types in self.get_topic_names_and_types():
            if name.endswith("/color") and "sensor_msgs/msg/Image" in types and name not in self.subs:
                self.subscribe(name)

    def on_image(self, topic, msg):
        img = image_to_bgr(msg)
        if img is None:
            return
        now = time.monotonic()
        feed = self.feeds[topic]
        feed["img"], feed["stamp"] = img, now
        feed["times"] = [t for t in feed["times"] if now - t < 1.0] + [now]

    def render(self):
        now = time.monotonic()
        tiles = []
        for topic in sorted(self.feeds):
            feed = self.feeds[topic]
            h = self.tile_height
            if feed["img"] is None:
                tile = np.zeros((h, h * 4 // 3, 3), np.uint8)
            else:
                img = feed["img"]
                tile = cv2.resize(img, (max(1, img.shape[1] * h // img.shape[0]), h))
            stale = feed["img"] is None or now - feed["stamp"] > STALE_AFTER_S
            label = f"{topic}  {len(feed['times'])} fps" if not stale else f"{topic}  NO SIGNAL"
            cv2.putText(tile, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(tile, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255) if stale else (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        if not tiles:
            canvas = np.zeros((self.tile_height, self.tile_height * 4 // 3, 3), np.uint8)
            cv2.putText(canvas, "Waiting for camera topics (*/color)...", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            return canvas
        return np.hstack(tiles)


def main():
    # handle Ctrl+C here, so the context is not shut down under spin_once
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = CameraViewer()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    cv2.namedWindow(node.window_name, cv2.WINDOW_NORMAL)
    try:
        # OpenCV windows must be driven from one thread, so spin and draw in the same loop.
        while rclpy.ok():
            executor.spin_once(timeout_sec=0.02)
            cv2.imshow(node.window_name, node.render())
            cv2.waitKey(1)
            if cv2.getWindowProperty(node.window_name, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed by the user; the rest of the launch keeps running
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
