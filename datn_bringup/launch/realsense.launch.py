from launch import LaunchDescription
from launch_ros.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    rs_share = get_package_share_directory("realsense2_camera")
    rs_launch = os.path.join(rs_share, "launch", "rs_launch.py")

    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(rs_launch),
            launch_arguments={
                "depth_module.depth_profile": "848x480x30",
                "rgb_camera.color_profile": "848x480x30",
                "align_depth.enable": "true",
                "enable_color": "true",
                "enable_depth": "true",
                "spatial_filter.enable": "true",
                "temporal_filter.enable": "true",
                "disparity_filter.enable": "false",
                "hole_filling_filter.enable": "false",
            }.items(),
        )
    ])
