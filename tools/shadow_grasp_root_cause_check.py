#!/usr/bin/env python3
import json
import time
from collections import Counter, defaultdict

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

TOPIC = "/vision_v2/phoi/grasp_result"
N = 20
TIMEOUT = 35.0


def avg(xs):
    xs = [float(x) for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


class Probe(Node):
    def __init__(self):
        super().__init__("shadow_grasp_probe")
        self.rows = []
        self.create_subscription(String, TOPIC, self.cb, 30)

    def cb(self, msg):
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        if isinstance(d, dict):
            self.rows.append(d)


def main():
    rclpy.init()
    node = Probe()

    deadline = time.monotonic() + TIMEOUT
    while rclpy.ok() and len(node.rows) < N and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)

    rows = node.rows
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

    print("\n========== SHADOW GRASP ROOT-CAUSE CHECK ==========")
    print(f"topic={TOPIC}")
    print(f"messages={len(rows)}")

    if not rows:
        print("ROOT_CAUSE=NO_GRASP_RESULT")
        print("ACTION=Kiem tra grasp_worker/GraspNet server co dang chay khong.")
        return 2

    outer_ok = [r for r in rows if r.get("ok") is True]
    outer_fail = [r for r in rows if r.get("ok") is not True]
    valid = [r for r in rows if r.get("shadow_grasp_valid") is True]

    states = Counter(str(r.get("state")) for r in rows)
    reasons = Counter(str(r.get("reason")) for r in rows)
    shadow_states = Counter(str(r.get("shadow_grasp_state")) for r in rows)
    reset_reasons = Counter(str(r.get("shadow_pose_reset_reason")) for r in rows)

    print("outer_state =", dict(states))
    print("outer_reason =", dict(reasons))
    print("shadow_state =", dict(shadow_states))
    print("reset_reason =", dict(reset_reasons))
    print(f"outer_ok={len(outer_ok)}/{len(rows)}")
    print(f"shadow_valid={len(valid)}/{len(rows)}")

    vals = defaultdict(list)
    for r in outer_ok:
        for k in (
            "candidate_count",
            "shadow_eligible_candidate_count",
            "shadow_grasp_track_count",
            "shadow_grasp_hits",
            "shadow_grasp_misses",
            "object_point_count",
            "diag_surface_plane_rms_mm",
            "diag_surface_plane_inlier_ratio",
            "diag_surface_tilt_from_camera_z_deg",
            "shadow_normal_delta_deg",
            "graspnet_request_latency_ms",
        ):
            v = r.get(k)
            if isinstance(v, (int, float)):
                vals[k].append(v)

    for k in (
        "candidate_count",
        "shadow_eligible_candidate_count",
        "shadow_grasp_track_count",
        "shadow_grasp_hits",
        "object_point_count",
        "diag_surface_plane_rms_mm",
        "diag_surface_plane_inlier_ratio",
        "diag_surface_tilt_from_camera_z_deg",
        "shadow_normal_delta_deg",
        "graspnet_request_latency_ms",
    ):
        a = avg(vals[k])
        print(f"{k}: {'-' if a is None else round(a, 4)}")

    print("\n---------- LAST 10 ----------")
    for r in rows[-10:]:
        print(
            "seq=", r.get("grasp_seq"),
            "ok=", r.get("ok"),
            "state=", r.get("state"),
            "reason=", r.get("reason"),
            "| shadow=", r.get("shadow_grasp_state"),
            "valid=", r.get("shadow_grasp_valid"),
            "eligible=", r.get("shadow_eligible_candidate_count"),
            "tracks=", r.get("shadow_grasp_track_count"),
            "hits=", r.get("shadow_grasp_hits"),
            "reset=", r.get("shadow_pose_reset_reason"),
            "cand=", r.get("candidate_count"),
            "rms=", r.get("diag_surface_plane_rms_mm"),
            "inlier=", r.get("diag_surface_plane_inlier_ratio"),
        )

    print("\n========== AUTO DIAGNOSIS ==========")

    if valid:
        print("ROOT_CAUSE=RECOVERED")
        print("RESULT=PASS: shadow_grasp da co pose hop le.")
        return 0

    if not outer_ok:
        common_reason = reasons.most_common(1)[0][0] if reasons else "UNKNOWN"
        print("ROOT_CAUSE=FAIL_BEFORE_SHADOW")
        print(f"DETAIL={common_reason}")
        if "STALE_RESPONSE" in common_reason:
            print("ACTION=Can xu ly stale response / target matching, chua sua shadow tracker.")
        elif "SYNC" in common_reason or "DEPTH" in common_reason:
            print("ACTION=Can xu ly RGB-depth sync / depth input truoc.")
        else:
            print("ACTION=Doc reason o tren; loi xay ra truoc _shadow_update().")
        return 2

    no_normal = sum(1 for r in outer_ok if r.get("shadow_grasp_state") == "NO_SURFACE_NORMAL")
    warming = sum(1 for r in outer_ok if r.get("shadow_grasp_state") == "WARMING")
    bad_rot = sum(1 for r in outer_ok if r.get("shadow_grasp_state") == "BAD_FINAL_ROTATION")

    if no_normal >= max(1, len(outer_ok) // 2):
        print("ROOT_CAUSE=NO_SURFACE_NORMAL")
        print("DETAIL=RANSAC/temporal surface plane dang tra ve None.")
        print("ACTION_1=Kiem tra object_point_count co >=100.")
        print("ACTION_2=Neu point du ma van None, can sua _estimate/_associate_surface_plane.")
        print("ACTION_3=Khong nen noi POS_GATE/ROT_GATE vi loi nam truoc candidate tracking.")
        return 2

    if warming >= max(1, len(outer_ok) // 2):
        elig = vals["shadow_eligible_candidate_count"]
        tracks = vals["shadow_grasp_track_count"]
        resets = [
            r.get("shadow_pose_reset_reason")
            for r in outer_ok
            if r.get("shadow_pose_reset") is True
        ]

        if elig and max(elig) == 0:
            print("ROOT_CAUSE=WARMING_NO_ELIGIBLE_CANDIDATE")
            print("DETAIL=Surface normal co, nhung tat ca GraspNet candidate bi loai boi MAX_SURFACE_ANGLE/score floor.")
            print("ACTION=Kiem tra candidate-vs-normal angle; co the can dieu chinh MAX_SURFACE_ANGLE_DEG sau khi xac nhan.")
            return 2

        if resets:
            rr = Counter(str(x) for x in resets)
            print("ROOT_CAUSE=WARMING_RESET_LOOP")
            print("DETAIL=", dict(rr))
            print("ACTION=Tracker dang bi reset lien tuc; can sua target/surface/yaw reset logic, khong giam MIN_HITS vo toi va.")
            return 2

        if elig and max(elig) > 0 and tracks and max(tracks) > 0:
            print("ROOT_CAUSE=WARMING_TRACK_NOT_MATURING")
            print("DETAIL=Co candidate hop le va co track, nhung track khong dat MIN_HITS=3.")
            print("ACTION=Kiem tra POS_GATE_MM=15 va ROT_GATE_DEG=25; neu candidate position dao dong >15 mm thi track bi tao lai lien tuc.")
            return 2

        print("ROOT_CAUSE=WARMING_UNKNOWN")
        print("ACTION=Gui output LAST 10 de chot patch.")
        return 2

    if bad_rot:
        print("ROOT_CAUSE=BAD_FINAL_ROTATION")
        print("ACTION=Sua _shadow_normal_aligned_rotation / kiem tra rotation matrix input.")
        return 2

    print("ROOT_CAUSE=UNKNOWN_SHADOW_INVALID")
    print("ACTION=Gui toan bo output nay de chot patch.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
