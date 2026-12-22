from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="datn_vision",
            executable="vision_runtime",
            name="vision_runtime_v2",
            output="screen",
            additional_env={
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "1",
            },
        ),
        Node(
            package="datn_vision",
            executable="vision_xyz",
            name="vision_xyz_v2",
            output="screen",
        ),
    ])
