"""ROS client for GUI.

Production rules:
- no cv_bridge
- latest-only RGB cache
- callbacks never touch Tk widgets
- GUI does not own RealSense
"""
