from setuptools import setup

package_name = "datn_grasp"

setup(
    name=package_name,
    version="0.2.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="hoanganh",
    maintainer_email="hoanganh@example.com",
    description="DATN V2 async point cloud and remote GraspNet worker.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "grasp_worker = datn_grasp.grasp_worker:main",
            "complete_vision = datn_grasp.complete_vision:main",
        ],
    },
)
