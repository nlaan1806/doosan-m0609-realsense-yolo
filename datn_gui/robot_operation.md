# Robot Operation

## 1. Overview

This document describes the operational workflow of the vision-guided grasping system using the Doosan M0609 collaborative robot.

The system integrates computer vision, ROS 2 communication, robot motion planning, and gripper control.

## 2. System Components

- **Vision System:** Detects objects and estimates their positions and orientations.
- **ROS 2:** Handles communication between the vision and robot control components.
- **Robot Control:** Processes target information and executes robot movements.
- **Gripper:** Performs object grasping and release operations.

## 3. Operational Workflow

1. Initialize the robot and vision system.
2. Capture RGB and depth data using the Intel RealSense D435.
3. Detect and identify objects using YOLO.
4. Estimate object positions and orientations.
5. Transform object coordinates into the robot coordinate system.
6. Send target information to the ROS 2 robot control system.
7. Move the Doosan M0609 to the target position.
8. Execute the grasping operation.
9. Move the object to the designated placement position.
10. Release the object and complete the operation.

## 4. Communication Between Components

The vision and robot control components exchange target information through ROS 2 communication.

The transmitted information may include:

- Object identification.
- Target position.
- Target orientation.
- Grasping status.

The exact message types and topic names depend on the implementation of the ROS 2 packages.

## 5. Safety Considerations

- Verify the robot workspace before operation.
- Ensure that the camera and gripper are properly installed.
- Check target coordinates before executing robot movements.
- Maintain a safe distance from the robot during automatic operation.
- Test robot movements at low speed before full operation.

## 6. Expected Operation

The integrated system enables the Doosan M0609 robot to use vision-based object information to perform automatic pick-and-place operations.
