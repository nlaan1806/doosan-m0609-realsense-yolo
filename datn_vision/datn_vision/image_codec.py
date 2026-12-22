"""ROS Image decoders migrated verbatim from validated Vision Runtime V2."""
from __future__ import annotations
import numpy as np

def ros_image_to_bgr(msg) -> np.ndarray:
    encoding = str(getattr(msg, "encoding", "")).lower()
    if encoding not in ("bgr8", "rgb8"):
        raise ValueError(f"unsupported_encoding:{getattr(msg, 'encoding', '')}")
    height = int(msg.height)
    width = int(msg.width)
    step = int(msg.step)
    channels = 3
    row_bytes = width * channels
    if height <= 0 or width <= 0:
        raise ValueError("invalid_image_shape")
    if step < row_bytes:
        raise ValueError(f"invalid_step:{step}<width*3:{row_bytes}")
    needed = step * height
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if raw.size < needed:
        raise ValueError(f"image_data_too_short:{raw.size}<required:{needed}")
    rows = raw[:needed].reshape(height, step)
    image = rows[:, :row_bytes].reshape(height, width, channels)
    if encoding == "rgb8":
        image = image[:, :, ::-1]
    return np.ascontiguousarray(image)


def ros_depth_image_to_meters(msg) -> np.ndarray:
    encoding = str(getattr(msg, "encoding", "")).lower()
    height = int(msg.height)
    width = int(msg.width)
    step = int(msg.step)
    if height <= 0 or width <= 0:
        raise ValueError("invalid_depth_shape")

    if encoding in ("16uc1", "mono16"):
        dtype = np.uint16
        bytes_per_pixel = 2
        scale = 0.001
    elif encoding == "32fc1":
        dtype = np.float32
        bytes_per_pixel = 4
        scale = 1.0
    else:
        raise ValueError(f"unsupported_depth_encoding:{getattr(msg, 'encoding', '')}")

    row_bytes = width * bytes_per_pixel
    if step < row_bytes:
        raise ValueError(f"invalid_depth_step:{step}<width*bpp:{row_bytes}")
    needed = step * height
    raw_u8 = np.frombuffer(msg.data, dtype=np.uint8)
    if raw_u8.size < needed:
        raise ValueError(f"depth_data_too_short:{raw_u8.size}<required:{needed}")
    rows = raw_u8[:needed].reshape(height, step)
    image = np.ascontiguousarray(rows[:, :row_bytes]).view(dtype).reshape(height, width)
    return np.ascontiguousarray(image.astype(np.float64) * scale)
