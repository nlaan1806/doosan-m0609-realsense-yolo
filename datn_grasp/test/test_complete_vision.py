from datn_grasp.matching import compatible_vision_grasp


def test_compatible():
    v = {"target_present": True, "class_id": 1, "class_name": "phoi_vuong", "locked_center": [100, 100]}
    g = {"target_present": True, "ok": True, "state": "VALID", "class_id": 1, "class_name": "phoi_vuong", "locked_center": [103, 102]}
    assert compatible_vision_grasp(v, g, 40.0)
