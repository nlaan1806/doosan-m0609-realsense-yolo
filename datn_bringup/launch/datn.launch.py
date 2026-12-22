from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os

def inc(name):
    base = get_package_share_directory("datn_bringup")
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(base, "launch", name))
    )

def generate_launch_description():
    # Start only RealSense + Vision by default during migration.
    # Add grasp/robot only after each phase passes.
    return LaunchDescription([
        inc("realsense.launch.py"),
        inc("vision.launch.py"),
    ])
