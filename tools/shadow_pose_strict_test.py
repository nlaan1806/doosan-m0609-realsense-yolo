#!/usr/bin/env python3
import json
import math
import time
from collections import Counter

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

TOPIC = "/vision_v2/phoi/grasp_result"
N_VALID = 20
TIMEOUT = 60.0


def unit(v):
    try:
        a = np.asarray(v, dtype=np.float64).reshape(-1)[:3]
        n = float(np.linalg.norm(a))
        if a.size != 3 or n <= 1e-12:
            return None
        return a / n
    except Exception:
        return None


def approach(R):
    try:
        M = np.asarray(R, dtype=np.float64).reshape(3, 3)
        return unit(M[:, 0])
    except Exception:
        return None


def vec_angle_deg(a, b, absdot=False):
    a = unit(a)
    b = unit(b)
    if a is None or b is None:
        return None
    c = float(np.dot(a, b))
    if absdot:
        c = abs(c)
    c = max(-1.0, min(1.0, c))
    return math.degrees(math.acos(c))


def rot_angle_deg(A, B):
    try:
        A = np.asarray(A, dtype=np.float64).reshape(3, 3)
        B = np.asarray(B, dtype=np.float64).reshape(3, 3)
        M = A.T @ B
        c = (float(np.trace(M)) - 1.0) / 2.0
        c = max(-1.0, min(1.0, c))
        return math.degrees(math.acos(c))
    except Exception:
        return None


def pos_delta_mm(a, b):
    try:
        a = np.asarray(a, dtype=np.float64).reshape(-1)[:3]
        b = np.asarray(b, dtype=np.float64).reshape(-1)[:3]
        return float(np.linalg.norm(b - a) * 1000.0)
    except Exception:
        return None


def tilt_from_normal(n):
    n = unit(n)
    if n is None:
        return None
    z = max(-1.0, min(1.0, abs(float(n[2]))))
    return math.degrees(math.acos(z))


class Probe(Node):
    def __init__(self):
        super().__init__("shadow_pose_strict_probe")
        self.valid = []
        self.all = []
        self.create_subscription(String, TOPIC, self.cb, 30)

    def cb(self, msg):
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        if not isinstance(d, dict):
            return
        self.all.append(d)
        if (
            d.get("ok") is True
            and d.get("state") == "VALID"
            and d.get("shadow_grasp_valid") is True
            and d.get("shadow_grasp_rotation_camera") is not None
            and d.get("shadow_grasp_position_camera_m") is not None
        ):
            self.valid.append(d)


def fmt(x, digits=3):
    return "-" if x is None else f"{x:.{digits}f}"


def main():
    rclpy.init()
    node = Probe()

    deadline = time.monotonic() + TIMEOUT
    while rclpy.ok() and len(node.valid) < N_VALID and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)

    rows = node.valid[-N_VALID:]
    all_rows = list(node.all)

    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

    print("\n========== STRICT SHADOW POSE TEST ==========")
    print(f"topic={TOPIC}")
    print(f"all_messages={len(all_rows)} valid_shadow={len(rows)}")

    if len(rows) < 3:
        print("RESULT=FAIL: KHONG DU SHADOW VALID")
        return 2

    full_jumps = []
    approach_jumps = []
    normal_jumps = []
    pos_jumps = []
    track_changes = 0
    candidate_changes = 0
    reset_rows = []
    big_rows = []

    prev = None
    for i, d in enumerate(rows, 1):
        R = d.get("shadow_grasp_rotation_camera")
        P = d.get("shadow_grasp_position_camera_m")
        N = d.get("shadow_surface_normal_filtered")

        if N is None:
            N = d.get("diag_surface_normal_camera")

        full = app = nd = pd = None
        track_changed = False
        cand_changed = False

        if prev is not None:
            full = rot_angle_deg(
                prev.get("shadow_grasp_rotation_camera"),
                R,
            )
            app = vec_angle_deg(
                approach(prev.get("shadow_grasp_rotation_camera")),
                approach(R),
                absdot=False,
            )

            pn = prev.get("shadow_surface_normal_filtered")
            if pn is None:
                pn = prev.get("diag_surface_normal_camera")
            nd = vec_angle_deg(pn, N, absdot=False)

            pd = pos_delta_mm(
                prev.get("shadow_grasp_position_camera_m"),
                P,
            )

            full_jumps.append(full)
            approach_jumps.append(app)
            normal_jumps.append(nd)
            pos_jumps.append(pd)

            track_changed = (
                prev.get("shadow_grasp_track_id")
                != d.get("shadow_grasp_track_id")
            )
            cand_changed = (
                prev.get("shadow_grasp_candidate_index")
                != d.get("shadow_grasp_candidate_index")
            )
            track_changes += int(track_changed)
            candidate_changes += int(cand_changed)

            if (
                (full is not None and full > 10.0)
                or (app is not None and app > 5.0)
                or (nd is not None and nd > 5.0)
                or (pd is not None and pd > 10.0)
            ):
                big_rows.append({
                    "i": i,
                    "seq": d.get("grasp_seq"),
                    "full": full,
                    "app": app,
                    "normal": nd,
                    "pos": pd,
                    "track_changed": track_changed,
                    "cand_changed": cand_changed,
                    "reset": d.get("shadow_pose_reset_reason"),
                })

        if d.get("shadow_pose_reset") is True:
            reset_rows.append(
                (d.get("grasp_seq"), d.get("shadow_pose_reset_reason"))
            )

        print(
            f"#{i:02d} "
            f"seq={d.get('grasp_seq')} "
            f"state={d.get('shadow_grasp_state')} "
            f"track={d.get('shadow_grasp_track_id')} "
            f"cand={d.get('shadow_grasp_candidate_index')} "
            f"hits={d.get('shadow_grasp_hits')} "
            f"eligible={d.get('shadow_eligible_candidate_count')} "
            f"tilt={fmt(d.get('diag_surface_tilt_from_camera_z_deg'),2)}° "
            f"inlier={fmt(d.get('diag_surface_plane_inlier_ratio'),3)} "
            f"rms={fmt(d.get('diag_surface_plane_rms_mm'),3)}mm "
            f"| dR={fmt(full,2)}° "
            f"dA={fmt(app,2)}° "
            f"dN={fmt(nd,2)}° "
            f"dP={fmt(pd,2)}mm "
            f"| reset={d.get('shadow_pose_reset_reason')}"
        )

        prev = d

    def vmax(xs):
        vals = [x for x in xs if x is not None]
        return max(vals) if vals else None

    print("\n========== SUMMARY ==========")
    print(f"MAX_FULL_ROT_JUMP_DEG={fmt(vmax(full_jumps),3)}")
    print(f"MAX_APPROACH_JUMP_DEG={fmt(vmax(approach_jumps),3)}")
    print(f"MAX_NORMAL_JUMP_DEG={fmt(vmax(normal_jumps),3)}")
    print(f"MAX_POSITION_JUMP_MM={fmt(vmax(pos_jumps),3)}")
    print(f"TRACK_CHANGES={track_changes}")
    print(f"CANDIDATE_INDEX_CHANGES={candidate_changes}")
    print(f"POSE_RESETS={len(reset_rows)} {reset_rows}")

    fail_states = Counter(
        str(r.get("state"))
        for r in all_rows
        if r.get("ok") is not True
    )
    print(f"NONVALID_STATES={dict(fail_states)}")

    print("\n========== AUTO DIAGNOSIS ==========")

    max_full = vmax(full_jumps) or 0.0
    max_app = vmax(approach_jumps) or 0.0
    max_norm = vmax(normal_jumps) or 0.0
    max_pos = vmax(pos_jumps) or 0.0

    if reset_rows:
        reasons = Counter(str(x[1]) for x in reset_rows)
        print("ROOT_CAUSE=POSE_RESET")
        print("RESET_REASONS=", dict(reasons))
    elif max_full > 20.0 and max_app <= 3.0 and max_norm <= 3.0:
        print("ROOT_CAUSE=IN_PLANE_ROLL_FLIP")
        print("DETAIL=Approach/normal on dinh nhung full rotation bi flip roll.")
    elif max_norm > 5.0:
        print("ROOT_CAUSE=SURFACE_NORMAL_UNSTABLE")
        print("DETAIL=Surface plane/normal dang nhay khi phoi dung yen.")
    elif track_changes > 0 and (max_full > 10.0 or max_pos > 10.0):
        print("ROOT_CAUSE=TRACK_SWITCH")
        print("DETAIL=Shadow dang doi grasp track lam pose nhay.")
    elif max_app > 5.0:
        print("ROOT_CAUSE=APPROACH_UNSTABLE")
        print("DETAIL=Huong approach tu shadow dang nhay.")
    elif max_pos > 10.0:
        print("ROOT_CAUSE=POSITION_UNSTABLE")
        print("DETAIL=Grasp position dang nhay.")
    else:
        print("ROOT_CAUSE=STABLE")
        print("RESULT=PASS")

    if big_rows:
        print("\nBIG_JUMP_ROWS:")
        for x in big_rows:
            print(x)

    print("============================================\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
