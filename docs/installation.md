# Installation Guide

## 1. System Requirements

This project integrates computer vision, object detection, depth estimation, ROS 2, and robotic manipulation.

### Hardware
- Doosan M0609 collaborative robot.
- Intel RealSense D435 depth camera.
- Computer capable of running the vision processing and ROS 2 components.
- Robotic gripper compatible with the robot.

### Software
- Python 3.
- ROS 2.
- Intel RealSense SDK (librealsense).
- Intel RealSense Python Wrapper (pyrealsense2).
- Ultralytics YOLO.
- OpenCV.
- NumPy.

## 2. Repository Setup

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/doosan-m0609-realsense-yolo.git
```

Enter the project directory:

```bash
cd doosan-m0609-realsense-yolo
```

## 3. Computer Vision Environment

The vision processing component uses Python and the following libraries:

- Ultralytics for YOLO object detection.
- OpenCV for image processing.
- NumPy for numerical calculations.
- pyrealsense2 for Intel RealSense camera access.

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Make sure the Intel RealSense SDK and camera drivers are installed and configured correctly.

## 4. ROS 2 Environment

Install ROS 2 according to the official documentation for the operating system and ROS 2 distribution being used.

Install the required ROS 2 dependencies declared in the package.xml files.

Build the ROS 2 workspace using:

```bash
colcon build
```

Source the workspace:

```bash
source install/setup.bash
```

## 5. YOLO Model

The trained YOLO model files are stored in the `models/` directory.

Use the appropriate model path when launching the object detection component.

## 6. Important Notes

- The vision processing and ROS 2 simulation components may run on separate computers.
- Ensure that the required ROS 2 communication and network configuration are properly set up when using multiple computers.
- Camera calibration parameters must be configured before performing robot grasping operations.
- Actual hardware operation should be tested carefully before executing automatic grasping.

## 7. Additional Information

Refer to the other documentation files in the `docs/` directory for system architecture, calibration, and project operation details.
