import io
import numpy as np
from datn_grasp.graspnet_client import GraspNetClient


def test_npz_contract():
    raw = GraspNetClient.sample_to_npz_bytes(
        object_points=np.zeros((300, 3), np.float32),
        scene_points=np.zeros((500, 3), np.float32),
        class_id=1,
        class_name="phoi_vuong",
        confidence=0.9,
        bbox_xyxy=[1, 2, 3, 4],
        object_median_z=0.88,
        camera_frame="camera_color_optical_frame",
        width=848,
        height=480,
        fx=600.0,
        fy=600.0,
        cx=424.0,
        cy=240.0,
    )
    d = np.load(io.BytesIO(raw), allow_pickle=False)
    assert d["object_points"].shape == (300, 3)
    assert d["scene_points"].shape == (500, 3)
    assert str(d["class_name"].item()) == "phoi_vuong"
    assert str(d["camera_frame"].item()) == "camera_color_optical_frame"


def test_response_candidates():
    data = {"top_grasps": [{"score": 0.9}, {"score": 0.8}]}
    assert len(GraspNetClient.response_candidates(data)) == 2
