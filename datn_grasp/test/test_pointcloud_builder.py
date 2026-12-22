import numpy as np
from datn_grasp.pointcloud_builder import ColorIntrinsics, PointCloudBuilder, polygon_to_mask


def test_polygon_mask_and_deprojection():
    intr = ColorIntrinsics(width=30, height=30, fx=15.0, fy=15.0, cx=15.0, cy=15.0)
    depth = np.ones((30, 30), dtype=np.float32)
    poly = [[2, 2], [27, 2], [27, 27], [2, 27]]
    b = PointCloudBuilder(
        depth_min_m=0.2,
        depth_max_m=1.5,
        mask_erode_px=0,
        min_object_points=10,
        max_object_points=1000,
        max_scene_points=1000,
        rng_seed=1,
    )
    s = b.build(depth_m=depth, mask_polygon=poly, intr=intr)
    assert s.object_points.shape[1] == 3
    assert s.scene_points.shape[1] == 3
    assert len(s.object_points) >= 10
    assert np.allclose(s.object_points[:, 2], 1.0)
    assert abs(s.object_median_z - 1.0) < 1e-6


def test_polygon_empty():
    m = polygon_to_mask([], 10, 10)
    assert m.shape == (10, 10)
    assert not m.any()
