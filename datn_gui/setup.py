from setuptools import setup
from glob import glob
import os

package_name = 'datn_gui'

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="hoanganh",
    maintainer_email="hoanganh@example.com",
    description="DATN V2 package: datn_gui",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            'control_center = datn_gui.control_center:main'
        ],
    },
)
