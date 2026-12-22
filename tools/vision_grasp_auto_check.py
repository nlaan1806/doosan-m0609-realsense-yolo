#!/usr/bin/env python3
import argparse
import json
import math
import statistics
import time
from collections import Counter

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def f(v):
    try:
        return float(v)
    except Exception:
        return None


def unit(v):
    try:
        a = np.asarray(v, dtype=np.float64).reshape(-1)
        if len(a) < 3:
            return None
        a = a[:3]
        n = float(np.linalg.norm(a))
        return a / n if n > 1e-12 else None
    except Exception:
        return None


def rot_angle_deg(Ra, Rb):
    try:
        A = np.asarray(Ra, dtype=np.float64).reshape(3, 3)
        B = np.asarray(Rb, dtype=np.float64).reshape(3, 3)
        R = A.T @ B
        c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
        return math.degrees(math.acos(c))
    except Exception:
        return None


def vec_angle_deg(a, b):
    a = unit(a)
    b = unit(b)
    if a is None or b is None:
        return None
    c = abs(float(np.dot(a, b)))
    c = max(-1.0, min(1.0, c))
    return math.degrees(math.acos(c))


def approach_from_R(R):
    try:
        R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        return unit(R[:, 0])
    except Exception:
        return None


def tilt_from_camera_z_deg(R):
    a = approach_from_R(R)
    if a is None:
        return None
    c = max(-1.0, min(1.0, abs(float(a[2]))))
    return math.degrees(math.acos(c))


def percentile(values, p):
    vals = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    i = (len(vals) - 1) * p
    lo = int(math.floor(i))
    hi = int(math.ceil(i))
    if lo == hi:
        return vals[lo]
    t = i - lo
    return vals[lo] * (1 - t) + vals[hi] * t


class AutoCheck(Node):
    def __init__(self, need_valid):
        super().__init__("datn_vision_grasp_auto_check")
        self.need_valid = need_valid
        self.subs = {}
        self.det = []
        self.grasp = []
        self.valid_shadow = []
        self.start = time.monotonic()
        self.last_discover = 0.0
        self.create_timer(0.5, self.discover)

    def discover(self):
        for name, types in self.get_topic_names_and_types():
            if "std_msgs/msg/String" not in types or name in self.subs:
                continue
            sub = self.create_subscription(
                String,
                name,
                lambda msg, topic=name: self.cb(msg, topic),
                20,
            )
            self.subs[name] = sub

    def cb(self, msg, topic):
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        if not isinstance(d, dict):
            return

        is_grasp = (
            d.get("source") == "DATN_GRASP_V2"
            or "shadow_grasp_valid" in d
            or "grasp_position_camera_m" in d
        )
        if is_grasp:
            row = dict(d)
            row["_topic"] = topic
            self.grasp.append(row)
            if bool(d.get("shadow_grasp_valid")) and d.get("shadow_grasp_rotation_camera") is not None:
                self.valid_shadow.append(row)
            return

        is_det = (
            "mask_polygon" in d
            or "target_present" in d
            or ("locked_center" in d and ("class_name" in d or "class_id" in d))
        )
        if is_det:
            row = dict(d)
            row["_topic"] = topic
            self.det.append(row)

    def done(self):
        return len(self.valid_shadow) >= self.need_valid


def med(vals):
    vals = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    return statistics.median(vals) if vals else None


def mx(vals):
    vals = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    return max(vals) if vals else None


def mn(vals):
    vals = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    return min(vals) if vals else None


def yesno(v):
    return "PASS" if v else "FAIL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=15)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()

    rclpy.init()
    node = AutoCheck(max(6, args.samples))

    print("\n=== DATN YOLO + GRASPNET AUTO CHECK ===")
    print("Dat phoi DUNG YEN trong camera. Neu muon test nghieng, hay nghieng phoi > 5 deg.")
    print(f"Dang thu {args.samples} shadow grasp hop le, timeout {args.timeout:.0f}s...\n")

    deadline = time.monotonic() + args.timeout
    try:
        while rclpy.ok() and time.monotonic() < deadline and not node.done():
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        pass

    det = node.det[-max(30, args.samples*3):]
    grasp = node.grasp[-max(30, args.samples*3):]
    valid = node.valid_shadow[-args.samples:]

    # Detector metrics
    det_tracked = [
        d for d in det
        if bool(d.get("target_present", True))
        and str(d.get("state", "")).upper() in ("TRACKED", "LOCKED", "VALID")
    ]
    classes = [
        str(d.get("class_name") or d.get("class") or d.get("label"))
        for d in det_tracked
        if d.get("class_name") is not None or d.get("class") is not None or d.get("label") is not None
    ]
    class_counts = Counter(classes)
    dominant_class = class_counts.most_common(1)[0][0] if class_counts else "-"
    class_ratio = (
        class_counts.most_common(1)[0][1] / len(classes)
        if classes else 0.0
    )
    confs = []
    for d in det_tracked:
        for k in ("confidence", "conf", "score"):
            if k in d:
                x = f(d.get(k))
                if x is not None:
                    confs.append(x)
                break

    # Grasp validity
    valid_ratio = len(valid) / max(1, min(args.samples, len(grasp))) if grasp else 0.0

    # Consecutive stability
    rot_jumps = []
    pos_jumps_mm = []
    normal_jumps = []
    for a, b in zip(valid, valid[1:]):
        ra = a.get("shadow_grasp_rotation_camera")
        rb = b.get("shadow_grasp_rotation_camera")
        ang = rot_angle_deg(ra, rb)
        if ang is not None:
            rot_jumps.append(ang)

        try:
            pa = np.asarray(a.get("shadow_grasp_position_camera_m"), dtype=float)
            pb = np.asarray(b.get("shadow_grasp_position_camera_m"), dtype=float)
            if pa.shape[0] >= 3 and pb.shape[0] >= 3:
                pos_jumps_mm.append(float(np.linalg.norm(pb[:3] - pa[:3]) * 1000.0))
        except Exception:
            pass

        na = a.get("shadow_surface_normal_filtered")
        nb = b.get("shadow_surface_normal_filtered")
        nang = vec_angle_deg(na, nb)
        if nang is not None:
            normal_jumps.append(nang)

    tilts = []
    widths_mm = []
    scores = []
    plane_rms = []
    plane_inlier = []
    normal_delta = []
    xyz = []

    for d in valid:
        t = f(d.get("diag_surface_tilt_from_camera_z_deg"))
        if t is None:
            t = tilt_from_camera_z_deg(d.get("shadow_grasp_rotation_camera"))
        if t is not None:
            tilts.append(t)

        w = f(d.get("shadow_grasp_width_m"))
        if w is not None:
            widths_mm.append(w * 1000.0)

        s = f(d.get("shadow_grasp_score"))
        if s is not None:
            scores.append(s)

        r = f(d.get("diag_surface_plane_rms_mm"))
        if r is not None:
            plane_rms.append(r)

        ir = f(d.get("diag_surface_plane_inlier_ratio"))
        if ir is not None:
            plane_inlier.append(ir)

        nd = f(d.get("shadow_normal_delta_deg"))
        if nd is not None:
            normal_delta.append(nd)

        p = d.get("shadow_grasp_position_camera_m")
        try:
            p = [float(p[0]), float(p[1]), float(p[2])]
            xyz.append(p)
        except Exception:
            pass

    # Conservative gates for a STATIONARY workpiece.
    enough_data = len(valid) >= max(6, min(args.samples, 10))
    det_ok = len(det_tracked) >= 5
    class_ok = bool(classes) and class_ratio >= 0.90
    shadow_ok = enough_data
    rot_ok = (mx(rot_jumps) is not None and mx(rot_jumps) <= 2.0)
    pos_ok = (mx(pos_jumps_mm) is not None and mx(pos_jumps_mm) <= 8.0)
    normal_ok = (mx(normal_jumps) is not None and mx(normal_jumps) <= 2.0)

    # Only gate plane quality when those diagnostics are present.
    plane_ok = True
    if plane_rms:
        plane_ok = plane_ok and med(plane_rms) <= 3.0
    if plane_inlier:
        # Production RANSAC accepts a dominant plane from >=25% of
        # object points. Keep the auto-check stricter, but do not
        # reject otherwise clean/stable planes merely for having
        # side/edge points inside the object mask.
        plane_ok = plane_ok and med(plane_inlier) >= 0.40

    overall = det_ok and class_ok and shadow_ok and rot_ok and pos_ok and normal_ok and plane_ok

    print("\n================ RESULT ================")
    print(f"Detector topic(s): {sorted(set(d['_topic'] for d in det)) if det else '-'}")
    print(f"Grasp topic(s):    {sorted(set(d['_topic'] for d in grasp)) if grasp else '-'}")
    print(f"Detector frames:   {len(det)} | tracked={len(det_tracked)}")
    print(f"Grasp frames:      {len(grasp)} | shadow valid used={len(valid)}")
    print()
    print(f"Class dominant:    {dominant_class}")
    print(f"Class stability:   {class_ratio*100:.1f}%  -> {yesno(class_ok)}")
    print(f"YOLO conf median:  {med(confs) if confs else '-'}")
    print()
    print(f"Shadow rot jump max:   {mx(rot_jumps):.3f} deg" if rot_jumps else "Shadow rot jump max:   -")
    print(f"Shadow pos jump max:   {mx(pos_jumps_mm):.3f} mm" if pos_jumps_mm else "Shadow pos jump max:   -")
    print(f"Surface normal jump:   {mx(normal_jumps):.3f} deg" if normal_jumps else "Surface normal jump:   -")
    print(f"Normal delta median:   {med(normal_delta):.3f} deg" if normal_delta else "Normal delta median:   -")
    print()
    print(f"Surface tilt median:   {med(tilts):.2f} deg" if tilts else "Surface tilt median:   -")
    if tilts:
        print("Inclined object check: " + ("YES" if med(tilts) >= 5.0 else "NO (<5 deg)"))
    print(f"Plane RMS median:      {med(plane_rms):.3f} mm" if plane_rms else "Plane RMS median:      -")
    print(f"Plane inlier median:   {med(plane_inlier):.3f}" if plane_inlier else "Plane inlier median:   -")
    print(f"Grasp width median:    {med(widths_mm):.1f} mm" if widths_mm else "Grasp width median:    -")
    print(f"Grasp score median:    {med(scores):.4f}" if scores else "Grasp score median:    -")
    if xyz:
        arr = np.asarray(xyz, dtype=float)
        mean = arr.mean(axis=0)
        std_mm = arr.std(axis=0) * 1000.0
        print(f"XYZ mean [m]:          [{mean[0]:.4f}, {mean[1]:.4f}, {mean[2]:.4f}]")
        print(f"XYZ std [mm]:          [{std_mm[0]:.3f}, {std_mm[1]:.3f}, {std_mm[2]:.3f}]")
    print()
    print(f"YOLO tracked:          {yesno(det_ok)}")
    print(f"Shadow valid data:     {yesno(shadow_ok)}")
    print(f"Rotation stable <=2°:  {yesno(rot_ok)}")
    print(f"Position stable <=8mm: {yesno(pos_ok)}")
    print(f"Normal stable <=2°:    {yesno(normal_ok)}")
    print(f"Plane quality:         {yesno(plane_ok)}")
    print("----------------------------------------")
    print("FINAL:", "PASS - READY FOR CAMERA->ROBOT/SIM BRIDGE" if overall
          else "FAIL/CHECK - CHUA NEN DAY SANG ROBOT")
    print("========================================\n")

    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

    raise SystemExit(0 if overall else 2)


if __name__ == "__main__":
    main()
