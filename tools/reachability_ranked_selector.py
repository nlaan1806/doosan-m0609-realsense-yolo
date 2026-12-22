#!/usr/bin/env python3

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from datn_robot.camera_to_robot import CameraToRobotTransform
from datn_robot.pick_candidate import candidate_from_robot_target
from datn_robot.pick_execution_policy import choose_execution_distance
from datn_robot.pick_geometry import pregrasp_position
from datn_robot.plan_only_validator import (
    CleanSupervisorPlanOnlyValidator,
)


TOPIC = "/vision_v2/phoi/grasp_result"

CALIBRATION = (
    Path.home()
    / "datn_v2_ws"
    / "calibration"
    / "camera_to_robot_calibration.json"
)

OUT = Path("/tmp/datn_reachable_robot_target.json")

# -------- collection --------
WAIT_FIRST_MATURE_S = 180.0
COLLECT_AFTER_FIRST_S = 35.0
MAX_PLAN_CANDIDATES = 8

# -------- PRE policy: KEEP current production values --------
DESIRED_M = 0.100
MINIMUM_M = 0.015
RESERVE_M = 0.0025
SHRINK_RATIO = 0.75
SPEED_PERCENT = 8.0

# -------- ranking weights --------
# Reachability is a HARD requirement and is not represented by these weights.
W_CENTER = 0.40
W_REPEAT = 0.30
W_CLEARANCE = 0.20
W_GRASPNET = 0.10

CENTER_SCALE_MM = 20.0
HITS_SATURATION = 12.0


def finite_vec3(v):
    try:
        if not isinstance(v, (list, tuple)) or len(v) != 3:
            return None
        out = [float(x) for x in v]
        if not all(math.isfinite(x) for x in out):
            return None
        return out
    except Exception:
        return None


def unit(v):
    q = finite_vec3(v)
    if q is None:
        return None

    n = math.sqrt(sum(x * x for x in q))

    if n <= 1e-12:
        return None

    return [x / n for x in q]


def tangent_distance_mm(
    grasp_position,
    surface_center,
    surface_normal,
):
    """
    Khoảng cách từ grasp tới tâm MẶT PHÔI,
    chỉ tính thành phần nằm trong mặt phẳng.

    Không phạt offset dọc theo surface normal.
    """

    p = finite_vec3(grasp_position)
    c = finite_vec3(surface_center)
    n = unit(surface_normal)

    if p is None or c is None or n is None:
        return None, None

    d = [
        p[i] - c[i]
        for i in range(3)
    ]

    normal_component = sum(
        d[i] * n[i]
        for i in range(3)
    )

    tangent = [
        d[i] - normal_component * n[i]
        for i in range(3)
    ]

    tangent_mm = (
        1000.0
        * math.sqrt(
            sum(x * x for x in tangent)
        )
    )

    normal_mm = abs(normal_component) * 1000.0

    return tangent_mm, normal_mm


def center_shift_px(a, b):
    try:
        return math.hypot(
            float(a[0]) - float(b[0]),
            float(a[1]) - float(b[1]),
        )
    except Exception:
        return math.inf


class MatureCollector(Node):

    def __init__(self):
        super().__init__("datn_ranked_grasp_collector")

        self.pool = {}

        self.first_mature_mono = None
        self.anchor_center_px = None
        self.anchor_class = None

        self.valid_messages = 0
        self.no_sync_messages = 0
        self.mature_observations = 0

        self.create_subscription(
            String,
            TOPIC,
            self.cb,
            10,
        )

    def clear_pool(self, reason):
        if self.pool:
            print(
                f"[POOL RESET] {reason}; "
                f"dropping {len(self.pool)} collected tracks"
            )

        self.pool.clear()
        self.first_mature_mono = None

    def cb(self, msg):
        try:
            d = json.loads(msg.data)
        except Exception:
            return

        if not isinstance(d, dict):
            return

        if d.get("state") == "NO_SYNCED_DEPTH":
            self.no_sync_messages += 1
            return

        if d.get("ok") is not True:
            return

        if d.get("state") != "VALID":
            return

        self.valid_messages += 1

        cls = d.get("class_name")
        center_px = d.get("locked_center")

        if self.anchor_class is None:
            self.anchor_class = cls

        if (
            cls is not None
            and self.anchor_class is not None
            and cls != self.anchor_class
        ):
            self.clear_pool(
                f"class changed {self.anchor_class} -> {cls}"
            )
            self.anchor_class = cls
            self.anchor_center_px = center_px

        if (
            isinstance(center_px, (list, tuple))
            and len(center_px) == 2
        ):
            if self.anchor_center_px is None:
                self.anchor_center_px = list(center_px)

            elif center_shift_px(
                self.anchor_center_px,
                center_px,
            ) > 40.0:
                self.clear_pool(
                    "locked_center shifted > 40 px"
                )
                self.anchor_center_px = list(center_px)

        modes = d.get(
            "shadow_mature_candidates_camera"
        )

        if not isinstance(modes, list) or not modes:
            return

        surface_center = finite_vec3(
            d.get("shadow_surface_center_camera_m")
        )

        surface_normal = unit(
            d.get("shadow_surface_normal_filtered")
        )

        if (
            surface_center is None
            or surface_normal is None
        ):
            return

        if self.first_mature_mono is None:
            self.first_mature_mono = time.monotonic()

            print()
            print(
                "[CAPTURE] first mature shadow mode detected"
            )
            print(
                "[CAPTURE] collecting alternative modes for "
                f"{COLLECT_AFTER_FIRST_S:.0f} s..."
            )

        for mode in modes:

            if not isinstance(mode, dict):
                continue

            try:
                track_id = int(mode["track_id"])
                hits = int(mode["hits"])
                misses = int(mode["misses"])
                score = float(mode["score"])

                p = finite_vec3(
                    mode.get("position_camera_m")
                )

                R = mode.get("rotation_camera")

                if p is None:
                    continue

                if (
                    not isinstance(R, (list, tuple))
                    or len(R) != 3
                    or any(
                        not isinstance(row, (list, tuple))
                        or len(row) != 3
                        for row in R
                    )
                ):
                    continue

                tangent_mm, normal_offset_mm = (
                    tangent_distance_mm(
                        p,
                        surface_center,
                        surface_normal,
                    )
                )

                if tangent_mm is None:
                    continue

                entry = {
                    "track_id": track_id,
                    "hits": hits,
                    "misses": misses,
                    "selected_by_shadow": bool(
                        mode.get("selected", False)
                    ),
                    "candidate_index": mode.get(
                        "candidate_index"
                    ),
                    "position_camera_m": p,
                    "rotation_camera": [
                        [float(x) for x in row]
                        for row in R
                    ],
                    "width_m": float(mode["width_m"]),
                    "score": score,
                    "surface_angle_deg": mode.get(
                        "surface_angle_deg"
                    ),
                    "surface_center_camera_m":
                        list(surface_center),
                    "surface_normal_camera":
                        list(surface_normal),
                    "center_tangent_mm":
                        float(tangent_mm),
                    "normal_offset_mm":
                        float(normal_offset_mm),
                    "class_id": d.get("class_id"),
                    "class_name": d.get("class_name"),
                    "confidence": d.get("confidence"),
                    "source_rgb_seq": d.get(
                        "source_rgb_seq"
                    ),
                    "source_rgb_stamp_s": d.get(
                        "source_rgb_stamp_s"
                    ),
                    "camera_frame": d.get(
                        "camera_frame"
                    ),
                    "grasp_seq": d.get("grasp_seq"),
                    "observed_mono": time.monotonic(),
                }

                old = self.pool.get(track_id)

                # Keep the strongest observation of the same track.
                if old is None:
                    self.pool[track_id] = entry

                else:
                    old_key = (
                        int(old["hits"]),
                        -int(old["misses"]),
                        -float(old["center_tangent_mm"]),
                    )

                    new_key = (
                        hits,
                        -misses,
                        -float(tangent_mm),
                    )

                    if new_key >= old_key:
                        self.pool[track_id] = entry

                self.mature_observations += 1

            except Exception:
                continue

    def collection_complete(self):
        if self.first_mature_mono is None:
            return False

        return (
            time.monotonic()
            - self.first_mature_mono
            >= COLLECT_AFTER_FIRST_S
        )


def robot_target_from_entry(tf, e):
    p_robot, R_robot = tf.transform_pose(
        e["position_camera_m"],
        e["rotation_camera"],
    )

    return {
        "source": "DATN_REACHABILITY_RANKED_V1",
        "ok": True,
        "state": "VALID",

        "source_rgb_seq": e.get(
            "source_rgb_seq"
        ),
        "source_rgb_stamp_s": e.get(
            "source_rgb_stamp_s"
        ),

        "camera_frame": e.get(
            "camera_frame"
        ),
        "robot_frame": "robot_base",

        "class_id": e.get("class_id"),
        "class_name": e.get("class_name"),
        "confidence": e.get("confidence"),

        "grasp_position_camera_m":
            e["position_camera_m"],
        "grasp_position_robot_m":
            p_robot,

        "grasp_rotation_camera":
            e["rotation_camera"],
        "grasp_rotation_robot":
            R_robot,

        "gripper_width_m":
            float(e["width_m"]),
        "grasp_score":
            float(e["score"]),

        "grasp_pose_source":
            "SHADOW_MATURE_REACHABILITY",

        "shadow_track_id":
            int(e["track_id"]),
        "shadow_hits":
            int(e["hits"]),
        "shadow_misses":
            int(e["misses"]),

        "surface_center_camera_m":
            e["surface_center_camera_m"],
        "surface_normal_camera":
            e["surface_normal_camera"],

        "surface_center_tangent_distance_mm":
            float(e["center_tangent_mm"]),
        "surface_normal_offset_mm":
            float(e["normal_offset_mm"]),
    }


def main():

    OUT.unlink(missing_ok=True)

    rclpy.init()

    collector = MatureCollector()

    print("=" * 68)
    print("DATN V2 - REACHABLE + STABLE + SURFACE-CENTER GRASP SELECTOR")
    print("PLAN ONLY - NO EXECUTION")
    print("=" * 68)
    print()
    print(
        "Hard gates:"
        " mature shadow + surface-safe + MoveIt reachable"
    )
    print(
        "Ranking:"
        " center 40% | repeat 30% | PRE 20% | GraspNet 10%"
    )
    print()
    print("Waiting for mature grasp modes...")

    deadline = (
        time.monotonic()
        + WAIT_FIRST_MATURE_S
        + COLLECT_AFTER_FIRST_S
    )

    while (
        rclpy.ok()
        and time.monotonic() < deadline
    ):
        rclpy.spin_once(
            collector,
            timeout_sec=0.20,
        )

        if collector.collection_complete():
            break

    pool = list(collector.pool.values())

    print()
    print("========== COLLECTION ==========")
    print(
        "valid_messages =",
        collector.valid_messages,
    )
    print(
        "no_sync_messages =",
        collector.no_sync_messages,
    )
    print(
        "mature_observations =",
        collector.mature_observations,
    )
    print(
        "unique_mature_tracks =",
        len(pool),
    )

    collector.destroy_node()

    if not pool:
        print()
        print("RESULT=FAIL")
        print("reason=no mature shadow track collected")
        print("EXECUTION=DISABLED")

        if rclpy.ok():
            rclpy.shutdown()

        return 2

    # Preliminary order only.
    # All candidates still have to pass MoveIt.
    pool.sort(
        key=lambda e: (
            float(e["center_tangent_mm"]),
            -int(e["hits"]),
            -float(e["score"]),
        )
    )

    pool = pool[:MAX_PLAN_CANDIDATES]

    print()
    print("========== MATURE POOL ==========")

    for i, e in enumerate(pool, 1):
        print(
            f"#{i:02d}",
            f"track={e['track_id']}",
            f"hits={e['hits']}",
            f"misses={e['misses']}",
            f"center={e['center_tangent_mm']:.2f}mm",
            f"normal_offset={e['normal_offset_mm']:.2f}mm",
            f"score={e['score']:.4f}",
            f"selected={e['selected_by_shadow']}",
        )

    tf = CameraToRobotTransform(CALIBRATION)

    validator = (
        CleanSupervisorPlanOnlyValidator()
    )

    validator.wait_ready()

    reachable = []

    try:
        print()
        print("========== MOVEIT REACHABILITY ==========")

        for i, e in enumerate(pool, 1):

            print()
            print(
                f"----- CANDIDATE {i}/{len(pool)} "
                f"TRACK {e['track_id']} -----"
            )

            try:
                target = robot_target_from_entry(
                    tf,
                    e,
                )

                candidate = (
                    candidate_from_robot_target(
                        target
                    )
                )

                print(
                    "center_surface_mm =",
                    round(
                        e["center_tangent_mm"],
                        3,
                    ),
                )

                print(
                    "hits =",
                    e["hits"],
                    "| misses =",
                    e["misses"],
                    "| score =",
                    round(e["score"], 4),
                )

                print(
                    "grasp_robot_mm =",
                    [
                        round(x * 1000.0, 3)
                        for x in
                        candidate.grasp_position_robot_m
                    ],
                )

                print(
                    "rpy_deg =",
                    [
                        round(x, 3)
                        for x in candidate.rpy_deg
                    ],
                )

                print(
                    "approach_robot =",
                    [
                        round(x, 6)
                        for x in
                        candidate.approach_axis_robot
                    ],
                )

                adaptive, probes = (
                    validator.adaptive_pregrasp(
                        grasp_position_robot_m=(
                            candidate
                            .grasp_position_robot_m
                        ),
                        approach_axis_robot=(
                            candidate
                            .approach_axis_robot
                        ),
                        rpy_deg=(
                            candidate.rpy_deg
                        ),
                        desired_distance_m=DESIRED_M,
                        minimum_distance_m=MINIMUM_M,
                        shrink_ratio=SHRINK_RATIO,

                        # PRE remains a free-pose MoveIt path.
                        path_mode="FREE_TCP",

                        speed_percent=SPEED_PERCENT,
                    )
                )

                if adaptive is None:
                    print(
                        "MOVEIT_RESULT=FAIL "
                        "reason=no feasible PRE"
                    )
                    continue

                boundary_m = (
                    adaptive.accepted_distance_m
                )

                decision = choose_execution_distance(
                    feasible_boundary_m=boundary_m,
                    minimum_distance_m=MINIMUM_M,
                    reserve_m=RESERVE_M,
                )

                if decision is None:
                    print(
                        "MOVEIT_RESULT=FAIL "
                        "reason=no full PRE reserve"
                    )
                    continue

                final_pre = pregrasp_position(
                    candidate
                    .grasp_position_robot_m,
                    candidate
                    .approach_axis_robot,
                    decision.execution_distance_m,
                )

                final_probe = validator.probe_pose(
                    position_robot_m=final_pre,
                    rpy_deg=candidate.rpy_deg,
                    path_mode="FREE_TCP",
                    speed_percent=SPEED_PERCENT,
                    owner="DATN_V2_RANKED_SELECTOR",
                )

                if not final_probe.success:
                    print(
                        "MOVEIT_RESULT=FAIL "
                        "reason=exact FINAL PRE failed"
                    )
                    continue

                row = {
                    "entry": e,
                    "target": target,
                    "candidate": candidate,

                    "boundary_m":
                        float(boundary_m),

                    "execution_distance_m":
                        float(
                            decision
                            .execution_distance_m
                        ),

                    "final_pre_m":
                        [
                            float(x)
                            for x in final_pre
                        ],
                }

                reachable.append(row)

                print(
                    "MOVEIT_RESULT=PASS",
                    f"boundary={boundary_m*1000:.2f}mm",
                    "final_pre="
                    f"{decision.execution_distance_m*1000:.2f}mm",
                )

            except Exception as exc:
                print(
                    "MOVEIT_RESULT=ERROR",
                    type(exc).__name__,
                    str(exc),
                )

        if not reachable:
            print()
            print("=" * 68)
            print("REACHABLE_GRASP=FAIL")
            print(
                "reason=all collected mature tracks "
                "failed MoveIt"
            )
            print("EXECUTION=DISABLED")
            print("=" * 68)

            return 3

        # ====================================================
        # RANK ONLY AMONG MOVEIT-PASS GRASPS
        # ====================================================

        max_score = max(
            max(
                0.0,
                float(r["entry"]["score"]),
            )
            for r in reachable
        )

        for r in reachable:
            e = r["entry"]

            # Near centre of visible top surface.
            center_component = math.exp(
                -float(e["center_tangent_mm"])
                / CENTER_SCALE_MM
            )

            # Repeated/stable temporal mode.
            repeat_component = min(
                1.0,
                float(e["hits"])
                / HITS_SATURATION,
            )

            # Small penalty if currently in HOLD/misses.
            repeat_component *= max(
                0.0,
                1.0
                - 0.10 * float(e["misses"]),
            )

            # Larger feasible PRE boundary gives more clearance.
            clearance_component = min(
                1.0,
                float(r["boundary_m"])
                / DESIRED_M,
            )

            # Relative GraspNet quality only.
            # This is NOT a probability of successful robot grasp.
            if max_score > 1e-12:
                graspnet_component = max(
                    0.0,
                    float(e["score"]),
                ) / max_score
            else:
                graspnet_component = 0.0

            rank_score = (
                W_CENTER * center_component
                + W_REPEAT * repeat_component
                + W_CLEARANCE
                * clearance_component
                + W_GRASPNET
                * graspnet_component
            )

            r["center_component"] = (
                center_component
            )
            r["repeat_component"] = (
                repeat_component
            )
            r["clearance_component"] = (
                clearance_component
            )
            r["graspnet_component"] = (
                graspnet_component
            )
            r["rank_score"] = rank_score

        reachable.sort(
            key=lambda r: r["rank_score"],
            reverse=True,
        )

        print()
        print("========== REACHABLE RANKING ==========")

        for i, r in enumerate(reachable, 1):
            e = r["entry"]

            print(
                f"#{i:02d}",
                f"track={e['track_id']}",
                f"TOTAL={r['rank_score']:.4f}",
                f"center={e['center_tangent_mm']:.2f}mm",
                f"hits={e['hits']}",
                f"PRE={r['boundary_m']*1000:.2f}mm",
                f"score={e['score']:.4f}",
            )

        winner = reachable[0]
        e = winner["entry"]

        target = dict(winner["target"])

        target.update({
            "reachability_selected": True,

            "selector":
                "DATN_REACHABILITY_RANKED_V1",

            "rank_score":
                float(winner["rank_score"]),

            "rank_weights": {
                "surface_center": W_CENTER,
                "temporal_repeat": W_REPEAT,
                "pre_clearance": W_CLEARANCE,
                "graspnet_relative": W_GRASPNET,
            },

            "rank_components": {
                "surface_center":
                    winner["center_component"],
                "temporal_repeat":
                    winner["repeat_component"],
                "pre_clearance":
                    winner["clearance_component"],
                "graspnet_relative":
                    winner["graspnet_component"],
            },

            "selected_pre_boundary_m":
                winner["boundary_m"],

            "selected_pre_distance_m":
                winner["execution_distance_m"],

            "selected_pre_position_robot_m":
                winner["final_pre_m"],
        })

        OUT.write_text(
            json.dumps(
                target,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print()
        print("=" * 68)
        print("REACHABLE_GRASP=PASS")
        print(
            "SELECTED_TRACK =",
            e["track_id"],
        )
        print(
            "CENTER_SURFACE_MM =",
            round(
                e["center_tangent_mm"],
                3,
            ),
        )
        print(
            "HITS =",
            e["hits"],
        )
        print(
            "GRASPNET_SCORE =",
            round(
                e["score"],
                5,
            ),
        )
        print(
            "PRE_BOUNDARY_MM =",
            round(
                winner["boundary_m"]
                * 1000.0,
                3,
            ),
        )
        print(
            "FINAL_PRE_MM =",
            round(
                winner["execution_distance_m"]
                * 1000.0,
                3,
            ),
        )
        print(
            "RANK_SCORE =",
            round(
                winner["rank_score"],
                5,
            ),
        )
        print(
            "SAVED =",
            OUT,
        )
        print("EXECUTION=DISABLED")
        print("=" * 68)

        return 0

    finally:
        validator.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
