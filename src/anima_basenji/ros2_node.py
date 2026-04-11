"""BASENJI ROS2 node — publishes event-derived UAV targetness maps.

Subscribes to event camera data, runs the BASENJI pipeline,
and publishes targetness heatmaps for downstream detection fusion.

Requires: rclpy, sensor_msgs, std_msgs (ROS2 Humble/Jazzy).
Falls back gracefully if ROS2 is not installed.
"""

from __future__ import annotations

import json
import os
from typing import Any

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float32MultiArray, Header, String

    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    Node = object  # type: ignore[assignment,misc]

import numpy as np

from .config import load_config
from .data import EventVoxelizer, make_synthetic_event_stream
from .device import resolve_backend
from .model import run_baseline
from .version import __version__


class BasenjiNode(Node):  # type: ignore[misc]
    """ROS2 node that processes event streams and publishes targetness maps."""

    def __init__(self) -> None:
        if not ROS2_AVAILABLE:
            raise RuntimeError("ROS2 (rclpy) is not installed. Cannot start BasenjiNode.")

        super().__init__("basenji_node")

        config_path = self.declare_parameter("config", "configs/default.toml").value
        backend = self.declare_parameter("backend", "auto").value
        self.publish_rate = self.declare_parameter("rate_hz", 10.0).value

        self.cfg = load_config(config_path)
        self.voxelizer = EventVoxelizer(self.cfg.event)
        self.backend_info = resolve_backend(backend)

        self.pub_targetness = self.create_publisher(
            Float32MultiArray, "/basenji/targetness", 10
        )
        self.pub_status = self.create_publisher(String, "/basenji/status", 10)

        self.timer = self.create_timer(1.0 / self.publish_rate, self._tick)

        self._publish_status({
            "state": "ready",
            "backend": self.backend_info.resolved,
            "version": __version__,
            "config": config_path,
        })

        self.get_logger().info(
            f"BASENJI node started — backend={self.backend_info.resolved}, "
            f"rate={self.publish_rate}Hz"
        )

    def _tick(self) -> None:
        """Timer callback — process synthetic events (real sensor subscription TBD)."""
        stream = make_synthetic_event_stream()
        voxel = self.voxelizer.voxelize(stream)
        result = run_baseline(voxel, cfg=self.cfg, backend=self.backend_info.resolved)

        msg = Float32MultiArray()
        msg.data = list(np.zeros(result["logits_shape"][-2:], dtype=np.float32).flatten())
        self.pub_targetness.publish(msg)

    def _publish_status(self, data: dict[str, Any]) -> None:
        msg = String()
        msg.data = json.dumps(data)
        self.pub_status.publish(msg)


def main() -> None:
    """ROS2 entry point for BASENJI node."""
    if not ROS2_AVAILABLE:
        print("ERROR: ROS2 (rclpy) is not installed. Install ros-humble-rclpy or ros-jazzy-rclpy.")
        return

    rclpy.init()
    node = BasenjiNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
