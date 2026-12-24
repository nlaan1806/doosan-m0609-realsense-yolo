# System Architecture

## 1. Overview

The system is designed to perform vision-guided robotic grasping using a Doosan M0609 collaborative robot, an Intel RealSense D435 depth camera, YOLO object detection, and ROS 2.

The system combines computer vision, 3D position estimation, coordinate transformation, and robotic manipulation.

## 2. Main System Components

### 2.1 Vision System

- Intel RealSense D435 captures RGB and depth images.
- YOLO detects and classifies objects.
- Image processing determines object centers and orientations.
- Depth information is used to estimate 3D object positions.

### 2.2 Coordinate Estimation

The vision system estimates object coordinates in the camera coordinate frame.

The estimated coordinates are transformed into the robot coordinate frame using camera-to-robot calibration.

### 2.3 ROS 2 and Robot Control

ROS 2 provides communication between system components.

The robot control and simulation components are responsible for receiving target information and coordinating the robot's grasping operations.

### 2.4 Robotic Manipulation

The Doosan M0609 robot uses the estimated object position and orientation to perform pick-and-place operations with its gripper.

## 3. System Workflow

1. The RealSense D435 captures RGB and depth data.
2. YOLO detects and classifies objects.
3. Image processing estimates object centers and orientations.
4. Depth processing estimates 3D coordinates.
5. Coordinate transformation converts camera coordinates into robot coordinates.
6. ROS 2 communicates target information to the robot control system.
7. The Doosan M0609 performs the grasping and placement operations.

## 4. Technologies

| Component | Technology |
|---|---|
| Robot | Doosan M0609 |
| Depth Camera | Intel RealSense D435 |
| Object Detection | YOLO |
| Image Processing | Python, OpenCV |
| Numerical Processing | NumPy |
| Middleware | ROS 2 |

## 5. System Objective

The objective is to develop an integrated robotic system capable of detecting objects, estimating their 3D positions and orientations, and performing automated grasping operations.
