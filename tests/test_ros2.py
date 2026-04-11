"""Tests for BASENJI ROS2 node — verifies import and graceful fallback."""

from anima_basenji.ros2_node import ROS2_AVAILABLE


def test_ros2_availability_flag():
    """ROS2 flag should be a boolean regardless of install state."""
    assert isinstance(ROS2_AVAILABLE, bool)


def test_ros2_node_import():
    """BasenjiNode class should be importable even without ROS2."""
    from anima_basenji.ros2_node import BasenjiNode
    assert BasenjiNode is not None


def test_ros2_main_import():
    """main() entry point should be importable."""
    from anima_basenji.ros2_node import main
    assert callable(main)
