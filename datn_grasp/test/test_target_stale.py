from datn_grasp.matching import same_target


def base(center):
    return {"target_present": True, "class_id": 1, "class_name": "phoi_vuong", "locked_center": center}


def test_same_target_small_motion():
    assert same_target(base([100, 100]), base([105, 104]), 40.0)


def test_changed_target_large_motion():
    assert not same_target(base([100, 100]), base([200, 200]), 40.0)
