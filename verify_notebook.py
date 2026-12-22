"""Comprehensive pure-Python 3.12 verification suite for all 3 notebooks, all docs, and 3D spatial math."""

import ast
import json
import math
import re
import unittest
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
NOTEBOOKS = [
    WORKSPACE / "spatial_3dgs_prototype.ipynb",
    WORKSPACE / "spatial_3dgs_v2_reasoning.ipynb",
    WORKSPACE / "video_to_3dgs_colab.ipynb",
    WORKSPACE / "train_native_3dgs_llm.ipynb",
    WORKSPACE / "eval_native_3dgs_llm.ipynb",
]
PY_MODULES = [
    WORKSPACE / "native_3dgs_llm.py",
    WORKSPACE / "build_3dgs_dataset.py",
    WORKSPACE / "extract_2d_crop_features.py",
    WORKSPACE / "run_train_v3_3a.py",
    WORKSPACE / "run_eval_v3_3a.py",
    WORKSPACE / "compare_v3_2_v3_3a.py",
    WORKSPACE / "test_v3_3a_gpu.py",
    WORKSPACE / "diagnose_token_usage.py",
    WORKSPACE / "grpo_rewards.py",
    WORKSPACE / "run_grpo_v3_3b.py",
    WORKSPACE / "test_v3_3b_gpu.py",
    WORKSPACE / "compare_sft_vs_grpo.py",
    WORKSPACE / "speed_v3_3c.py",
    WORKSPACE / "quantize_w4_v3_3c.py",
    WORKSPACE / "plot_speed_v3_3c.py",
    WORKSPACE / "speed_v3_6.py",
    WORKSPACE / "verify_worked_math.py",
    WORKSPACE / "test_v3_6_tools_cpu.py",
    WORKSPACE / "scenesplat_check_v3_3c.py",
    WORKSPACE / "gates_v3_4.py",
    WORKSPACE / "compare_v3_4.py",
    WORKSPACE / "probe_direction_v3_4.py",
    WORKSPACE / "test_v3_4_gpu.py",
    WORKSPACE / "worked_directions_v3_5.py",
    WORKSPACE / "dev_check_v3_5.py",
    WORKSPACE / "gates_v3_5.py",
    WORKSPACE / "compare_v3_5.py",
    WORKSPACE / "compare_v3_6.py",
    WORKSPACE / "probe_height_v3_6.py",
    WORKSPACE / "color_test_v3_7.py",
    WORKSPACE / "color_probe_v3_7.py",
    WORKSPACE / "color_compare_v3_7.py",
    WORKSPACE / "run_grpo_v3_7.py",
    WORKSPACE / "test_grpo_v3_7_cpu.py",
]
DOCS = [
    WORKSPACE / "research_findings.md",
    WORKSPACE / "video_to_3d_and_spatial_reasoning.md",
    WORKSPACE / "COLAB_GUIDE.md",
    WORKSPACE / "overnight_report.md",
    WORKSPACE / "iteration2_report.md",
    WORKSPACE / "iteration3_report.md",
    WORKSPACE / "iteration3_1_report.md",
    WORKSPACE / "iteration3_2_report.md",
    WORKSPACE / "iteration3_3a_report.md",
    WORKSPACE / "iteration3_3b_report.md",
    WORKSPACE / "iteration3_3c_report.md",
    WORKSPACE / "iteration3_4_report.md",
    WORKSPACE / "iteration3_5_report.md",
    WORKSPACE / "iteration3_6_report.md",
    WORKSPACE / "iteration3_7_report.md",
    WORKSPACE / "iteration3_5_report.md",
    WORKSPACE / "AGENTS.md",
    WORKSPACE / "CLAUDE.md",
]
SH_C0 = 0.28209479177387814


def v_add(a, b): return [a[i] + b[i] for i in range(3)]
def v_sub(a, b): return [a[i] - b[i] for i in range(3)]
def v_scale(a, s): return [a[i] * s for i in range(3)]
def v_dot(a, b): return sum(a[i] * b[i] for i in range(3))
def v_cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def v_norm(a): return math.sqrt(v_dot(a, a))
def v_unit(a):
    n = v_norm(a) + 1e-8
    return [x / n for x in a]
def det3(R):
    return (
        R[0][0]*(R[1][1]*R[2][2]-R[1][2]*R[2][1])
        - R[0][1]*(R[1][0]*R[2][2]-R[1][2]*R[2][0])
        + R[0][2]*(R[1][0]*R[2][1]-R[1][1]*R[2][0])
    )


def orthonormal_basis_from_up(up_vec):
    up = v_unit(up_vec)
    ref = [1.0, 0.0, 0.0] if abs(v_dot(up, [1.0, 0.0, 0.0])) <= 0.9 else [0.0, 1.0, 0.0]
    u = v_unit(v_cross(ref, up))
    v = v_unit(v_cross(up, u))
    return u, v, up


def look_at_opencv_py(eye, target, up_vec):
    up = v_unit(up_vec)
    fwd = v_sub(target, eye)
    fn = v_norm(fwd)
    forward = [0.0, 0.0, 1.0] if fn < 1e-8 else [x / fn for x in fwd]
    if abs(v_dot(forward, up)) > 0.995:
        fb = [1.0, 0.0, 0.0] if abs(v_dot(forward, [1.0, 0.0, 0.0])) <= 0.9 else [0.0, 1.0, 0.0]
        right = v_unit(v_cross(forward, fb))
    else:
        right = v_unit(v_cross(forward, up))
    down = v_unit(v_cross(forward, right))
    R = [right, down, forward]
    t = [-v_dot(R[i], eye) for i in range(3)]
    return R, t


def transform_pt(R, t, p):
    return [v_dot(R[i], p) + t[i] for i in range(3)]


def allocentric_relation_py(observer_pos, facing_pos, target_pos, up_v, metric_scale=1.0):
    up = v_unit(up_v)
    f_raw = v_sub(facing_pos, observer_pos)
    f_h = v_sub(f_raw, v_scale(up, v_dot(f_raw, up)))
    if v_norm(f_h) < 1e-6:
        forward, _, _ = orthonormal_basis_from_up(up)
    else:
        forward = v_unit(f_h)
    right = v_unit(v_cross(forward, up))
    delta = v_sub(target_pos, observer_pos)
    fwd_d = v_dot(delta, forward) * metric_scale
    rgt_d = v_dot(delta, right) * metric_scale
    up_d = v_dot(delta, up) * metric_scale
    angle_deg = math.degrees(math.atan2(rgt_d, fwd_d))
    if abs(angle_deg) <= 22.5:
        h_lbl = "directly in front"
    elif 22.5 < angle_deg <= 67.5:
        h_lbl = "front-right"
    elif 67.5 < angle_deg <= 112.5:
        h_lbl = "directly to the right"
    elif 112.5 < angle_deg <= 157.5:
        h_lbl = "back-right"
    elif abs(angle_deg) > 157.5:
        h_lbl = "directly behind"
    elif -157.5 <= angle_deg < -112.5:
        h_lbl = "back-left"
    elif -112.5 <= angle_deg < -67.5:
        h_lbl = "directly to the left"
    else:
        h_lbl = "front-left"
    return fwd_d, rgt_d, up_d, angle_deg, h_lbl


def quat_wxyz_to_rot(q):
    w, x, y, z = v_unit(q)
    return [
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ]


def cov_from_rot_scale(R, s):
    # Sigma = R @ diag(s^2) @ R^T
    s2 = [x*x for x in s]
    return [[sum(R[i][k] * s2[k] * R[j][k] for k in range(3)) for j in range(3)] for i in range(3)]


class TestAllDeliverables(unittest.TestCase):
    def test_all_notebooks_valid_json_and_metadata(self):
        for nb_path in NOTEBOOKS:
            self.assertTrue(nb_path.exists(), f"Missing {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4, nb_path.name)
            self.assertIn("colab", nb.get("metadata", {}), nb_path.name)
            self.assertEqual(nb["metadata"].get("accelerator"), "GPU", nb_path.name)
            self.assertGreaterEqual(len(nb["cells"]), 4, nb_path.name)
            for i, cell in enumerate(nb["cells"]):
                self.assertIn(cell["cell_type"], ("markdown", "code"))
                self.assertTrue("".join(cell["source"]).strip(), f"{nb_path.name} cell {i} empty")

    def test_all_code_cells_parse_ast(self):
        for nb_path in NOTEBOOKS:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            for i, cell in enumerate(nb["cells"]):
                if cell["cell_type"] != "code":
                    continue
                lines = [("\n" if ln.lstrip().startswith(("!", "%")) else ln) for ln in cell["source"]]
                try:
                    ast.parse("".join(lines), filename=f"{nb_path.name}:cell_{i}")
                except SyntaxError as exc:
                    self.fail(f"Syntax error in {nb_path.name} cell {i} ({cell.get('id')}): {exc}")

    def test_all_docs_exist_and_no_placeholders(self):
        for doc in DOCS:
            self.assertTrue(doc.exists(), f"Missing {doc}")
            txt = doc.read_text(encoding="utf-8")
            self.assertGreater(len(txt), 1000, doc.name)
            self.assertIsNone(re.search(r"\b(TODO|TBD|FIXME|XXX)\b|\[URL\]|\[link\]", txt), f"Placeholder in {doc.name}")
            self.assertIsNone(re.search(r"\]\(\s*\)", txt), f"Empty link in {doc.name}")

    def test_look_at_opencv_including_bev_topdown(self):
        # Standard views + top-down BEV looking straight down along -up using horizontal u_ax as cam_up
        for up in ([0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]):
            u, v, up_u = orthonormal_basis_from_up(up)
            # BEV eye directly above origin looking straight down
            eye = v_scale(up_u, 4.0)
            R, t = look_at_opencv_py(eye, [0.0, 0.0, 0.0], u)
            for r in range(3):
                self.assertAlmostEqual(v_norm(R[r]), 1.0, places=5)
            self.assertAlmostEqual(det3(R), 1.0, places=5)
            p_cam = transform_pt(R, t, [0.0, 0.0, 0.0])
            self.assertAlmostEqual(p_cam[2], 4.0, places=4)
            self.assertAlmostEqual(p_cam[0], 0.0, places=4)
            self.assertAlmostEqual(p_cam[1], 0.0, places=4)

    def test_allocentric_perspective_transform_all_up_axes(self):
        # Case 1: +Y up, stand at origin facing -Z
        f, r, u, ang, lbl = allocentric_relation_py([0, 0, 0], [0, 0, -3], [-1, 0, -2], [0, 1, 0])
        self.assertAlmostEqual(f, 2.0, places=5)
        self.assertAlmostEqual(r, -1.0, places=5)
        self.assertLess(ang, 0.0)
        self.assertEqual(lbl, "front-left")
        f2, r2, u2, ang2, lbl2 = allocentric_relation_py([0, 0, 0], [0, 0, -3], [1, 1.5, 0], [0, 1, 0])
        self.assertAlmostEqual(r2, 1.0, places=5)
        self.assertAlmostEqual(u2, 1.5, places=5)
        self.assertAlmostEqual(ang2, 90.0, places=4)
        self.assertEqual(lbl2, "directly to the right")

        # All 8 horizontal octants (specifically catches -43.6 deg -> "front-left" regression!)
        octants = [
            ([0, 0, -2], "directly in front"),
            ([1, 0, -1], "front-right"),
            ([2, 0, 0], "directly to the right"),
            ([1, 0, 1], "back-right"),
            ([0, 0, 2], "directly behind"),
            ([-1, 0, 1], "back-left"),
            ([-2, 0, 0], "directly to the left"),
            ([-2.255, 0, -2.368], "front-left"),  # exact Q1 slippers -43.6 deg regression test
        ]
        for tgt, expected in octants:
            _, _, _, _, got = allocentric_relation_py([0, 0, 0], [0, 0, -5], tgt, [0, 1, 0])
            self.assertEqual(got, expected, f"tgt={tgt}: expected {expected}, got {got}")

        # Case 2: +Z up, stand at origin facing +Y: (-2, 1, 0) is front-left
        f3, r3, u3, _, lbl3 = allocentric_relation_py([0, 0, 0], [0, 5, 0], [-2, 1, 0], [0, 0, 1])
        self.assertAlmostEqual(f3, 1.0, places=5)
        self.assertAlmostEqual(r3, -2.0, places=5)
        self.assertEqual(lbl3, "front-left")

        # Case 3: COLMAP -Y up, stand at origin facing +Z: (+1, 0, 2) is front-right
        f4, r4, u4, _, lbl4 = allocentric_relation_py([0, 0, 0], [0, 0, 4], [1, -0.5, 2], [0, -1, 0])
        self.assertAlmostEqual(f4, 2.0, places=5)
        self.assertAlmostEqual(r4, 1.0, places=5)
        self.assertAlmostEqual(u4, 0.5, places=5)
        self.assertEqual(lbl4, "front-right")

    def test_doubled_key_json_sanitizer(self):
        bad = '{"label": "label": "slippers", "confidence": 0.98}'
        fixed = re.sub(r'"(\w+)"\s*:\s*"\1"\s*:\s*', r'"\1": ', bad)
        obj = json.loads(fixed)
        self.assertEqual(obj["label"], "slippers")
        self.assertAlmostEqual(obj["confidence"], 0.98)

    def test_unobstructed_arc_stays_in_front_hemisphere(self):
        target = [0.0, 0.0, 0.0]
        up = [0.0, 1.0, 0.0]
        pref_cam = [0.0, 0.5, 3.0]
        appr_h = v_unit([0.0, 0.0, 3.0])
        side = v_unit(v_cross(up, appr_h))
        for deg in (-44.0, -14.66, 14.66, 44.0):
            rad = math.radians(deg)
            d_dir = v_add(v_scale(appr_h, math.cos(rad)), v_scale(side, math.sin(rad)))
            self.assertGreater(v_dot(d_dir, appr_h), 0.7)  # strictly inside unobstructed front cone

    def test_viser_covariance_symmetric_and_spd(self):
        R = quat_wxyz_to_rot([0.8, 0.2, -0.4, 0.3])
        cov = cov_from_rot_scale(R, [0.1, 0.25, 0.05])
        # Symmetry
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(cov[i][j], cov[j][i], places=8)
        # Positive definiteness on test vectors
        for vec in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -2, 3], [-0.5, 0.7, 0.2]):
            qform = sum(vec[i] * cov[i][j] * vec[j] for i in range(3) for j in range(3))
            self.assertGreater(qform, 0.0)

    def test_sh_and_opacity_roundtrips(self):
        for val in (0.0, 0.25, 0.5, 0.9, 1.0):
            f_dc = (val - 0.5) / SH_C0
            self.assertAlmostEqual(max(0.0, min(1.0, f_dc * SH_C0 + 0.5)), val, places=5)
        for a in (0.02, 0.3, 0.85, 0.98):
            logit = math.log(a / (1.0 - a))
            self.assertAlmostEqual(1.0 / (1.0 + math.exp(-logit)), a, places=6)

    def test_ransac_floor_plane_alignment(self):
        import random
        rng = random.Random(42)
        tilt = math.radians(14.0)
        # True tilted up normal (14 deg tilted toward +X from +Y)
        up_true = [math.sin(tilt), math.cos(tilt), 0.0]
        u_ax, v_ax, _ = orthonormal_basis_from_up(up_true)
        pts = []
        # 240 floor points on tilted plane
        for _ in range(240):
            a, b = rng.uniform(-3, 3), rng.uniform(-3, 3)
            noise = rng.uniform(-0.01, 0.01)
            pts.append([a*u_ax[i] + b*v_ax[i] + noise*up_true[i] for i in range(3)])
        # 60 furniture points above floor
        for _ in range(60):
            a, b, c = rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(0.5, 1.8)
            pts.append([a*u_ax[i] + b*v_ax[i] + c*up_true[i] for i in range(3)])
        # 30 outlier wall points (normal perpendicular to up_init=[0,1,0])
        for _ in range(30):
            pts.append([2.9, rng.uniform(0.0, 2.0), rng.uniform(-2, 2)])

        up_init = [0.0, 1.0, 0.0]
        min_cos = math.cos(math.radians(35.0))
        dist_thresh = 0.08
        best_cnt, best_n = 0, up_init
        for _ in range(300):
            p0, p1, p2 = rng.sample(pts, 3)
            n = v_cross(v_sub(p1, p0), v_sub(p2, p0))
            nn = v_norm(n)
            if nn < 1e-6:
                continue
            n = [x / nn for x in n]
            if v_dot(n, up_init) < 0:
                n = [-x for x in n]
            if v_dot(n, up_init) < min_cos:
                continue
            cnt = sum(1 for p in pts if abs(v_dot(v_sub(p, p0), n)) <= dist_thresh)
            if cnt > best_cnt:
                best_cnt, best_n = cnt, n
        err_deg = math.degrees(math.acos(max(-1.0, min(1.0, v_dot(best_n, up_true)))))
        self.assertLess(err_deg, 1.0, f"Expected <1 deg error on 14-deg tilted floor, got {err_deg:.2f}")
        self.assertGreater(best_cnt, 200)

    def test_bev_label_deoverlap(self):
        def deoverlap(boxes, img_w, img_h, pad=4, max_iters=45):
            out = [dict(b) for b in boxes]
            for b in out:
                b["x"] = min(max(4.0, b["x"]), img_w - 4.0 - b["w"])
                b["y"] = min(max(4.0, b["y"]), img_h - 4.0 - b["h"])
            for _ in range(max_iters):
                moved = False
                for i in range(len(out)):
                    for j in range(i + 1, len(out)):
                        bi, bj = out[i], out[j]
                        ox = min(bi["x"] + bi["w"], bj["x"] + bj["w"]) + pad - max(bi["x"], bj["x"])
                        oy = min(bi["y"] + bi["h"], bj["y"] + bj["h"]) + pad - max(bi["y"], bj["y"])
                        if ox > 0 and oy > 0:
                            moved = True
                            if oy <= ox:
                                s = oy * 0.5 + 0.5
                                if (bi["y"] + bi["h"]/2, i) < (bj["y"] + bj["h"]/2, j):
                                    bi["y"] -= s; bj["y"] += s
                                else:
                                    bi["y"] += s; bj["y"] -= s
                            else:
                                s = ox * 0.5 + 0.5
                                if (bi["x"] + bi["w"]/2, i) < (bj["x"] + bj["w"]/2, j):
                                    bi["x"] -= s; bj["x"] += s
                                else:
                                    bi["x"] += s; bj["x"] -= s
                            for b in (bi, bj):
                                b["x"] = min(max(4.0, b["x"]), img_w - 4.0 - b["w"])
                                b["y"] = min(max(4.0, b["y"]), img_h - 4.0 - b["h"])
                if not moved:
                    break
            return out

        stacked = [{"x": 200.0 + (k % 2) * 5, "y": 200.0 + k * 2, "w": 90.0, "h": 18.0} for k in range(6)]
        res = deoverlap(stacked, 560, 560, pad=4, max_iters=45)
        for i in range(len(res)):
            b = res[i]
            self.assertGreaterEqual(b["x"], 4.0)
            self.assertGreaterEqual(b["y"], 4.0)
            self.assertLessEqual(b["x"] + b["w"], 556.0)
            self.assertLessEqual(b["y"] + b["h"], 556.0)
            for j in range(i + 1, len(res)):
                bj = res[j]
                ox = min(b["x"] + b["w"], bj["x"] + bj["w"]) - max(b["x"], bj["x"])
                oy = min(b["y"] + b["h"], bj["y"] + bj["h"]) - max(b["y"], bj["y"])
                self.assertFalse(ox > 0 and oy > 0, f"Boxes {i} and {j} still overlap: {b} vs {bj}")

    def test_3d_instance_clustering(self):
        # Pure-Python union-find equivalent of scipy connected components
        centers = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        pts = []
        for cx, cy, cz in centers:
            for k in range(15):
                pts.append([cx + 0.02 * (k % 5), cy + 0.02 * (k // 5), cz])
        # Tiny noise cluster (3 pts < min_pts=12)
        pts.extend([[5.0, 5.0, 5.0], [5.01, 5.0, 5.0], [5.0, 5.01, 5.0]])
        eps = 0.2
        n = len(pts)
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for i in range(n):
            for j in range(i + 1, n):
                if v_norm(v_sub(pts[i], pts[j])) <= eps:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
        groups = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(i)
        valid = [g for g in groups.values() if len(g) >= 12]
        self.assertEqual(len(valid), 3)
        self.assertEqual(sorted(len(g) for g in valid), [15, 15, 15])

    def test_fruit_ripeness_grading_hsv(self):
        import colorsys
        def grade_rgb_list(rgb_list):
            red_c = yel_c = grn_c = 0
            r_sum = g_sum = 0.0
            for r, g, b in rgb_list:
                r_sum += r; g_sum += g
                h, s, v = colorsys.rgb_to_hsv(r, g, b)
                if (h < 0.08 or h > 0.90) and s > 0.25 and v > 0.15:
                    red_c += 1
                elif 0.08 <= h < 0.18 and s > 0.25 and v > 0.20:
                    yel_c += 1
                elif 0.18 <= h <= 0.45 and s > 0.20 and v > 0.15:
                    grn_c += 1
            n = len(rgb_list)
            mr, mg = r_sum / n, g_sum / n
            ri = (mr - mg) / (mr + mg + 1e-5)
            rf, yf = red_c / n, yel_c / n
            if rf >= 0.35 or ri >= 0.18:
                return "ripe"
            elif rf >= 0.12 or yf >= 0.30 or ri >= 0.0:
                return "turning"
            return "unripe"

        self.assertEqual(grade_rgb_list([(0.85, 0.12, 0.12)] * 20), "ripe")
        self.assertEqual(grade_rgb_list([(0.85, 0.72, 0.15)] * 20), "turning")
        self.assertEqual(grade_rgb_list([(0.22, 0.72, 0.18)] * 20), "unripe")

    def test_v3_notebooks_and_scripts_parse_ast(self):
        for py_path in PY_MODULES:
            self.assertTrue(py_path.exists(), f"Missing {py_path}")
            src = py_path.read_text(encoding="utf-8")
            ast.parse(src, filename=py_path.name)

    def test_canonicalize_scene_to_z_up(self):
        import sys
        sys.path.insert(0, str(WORKSPACE))
        import native_3dgs_llm as n3d
        # Rotate tilted -Y up normal (27.08 deg tilt like room.ply!) -> [0, 0, +1]
        up_in = [0.0016, -0.8904, -0.4552]
        R = n3d.rodrigues_align_to_z_up_py(up_in)
        def matvec(M, v): return [sum(M[i][j] * v[j] for j in range(3)) for i in range(3)]
        out = matvec(R, up_in)
        self.assertAlmostEqual(out[0], 0.0, places=4)
        self.assertAlmostEqual(out[1], 0.0, places=4)
        self.assertAlmostEqual(out[2], 1.0, places=4)
        self.assertAlmostEqual(det3(R), 1.0, places=5)
        # Edge case: exact anti-parallel [0, 0, -1]
        R_flip = n3d.rodrigues_align_to_z_up_py([0.0, 0.0, -1.0])
        self.assertAlmostEqual(matvec(R_flip, [0.0, 0.0, -1.0])[2], 1.0, places=5)
        self.assertAlmostEqual(det3(R_flip), 1.0, places=5)

    def test_fourier_positional_encoding_3d_shapes_and_bounds(self):
        import sys
        sys.path.insert(0, str(WORKSPACE))
        import native_3dgs_llm as n3d
        e1 = n3d.fourier_encode_6d_py([1.2, -2.5, 0.4, 0.8, 0.5, 0.9])
        e2 = n3d.fourier_encode_6d_py([1.2, -2.5, 0.45, 0.8, 0.5, 0.9])
        e_neg = n3d.fourier_encode_6d_py([-3.8, 3.8, 0.0, 1.0, 1.0, 1.0])
        self.assertEqual(len(e1), n3d.POS_FEAT_DIM)
        self.assertEqual(n3d.POS_FEAT_DIM, 150)
        self.assertTrue(all(math.isfinite(x) for x in e1))
        self.assertTrue(all(-1.0001 <= x <= 1.0001 for x in e1[6:]))
        # Distinct coordinates produce distinct encodings across +/-4m
        diff = sum(abs(a - b) for a, b in zip(e1, e2))
        self.assertGreater(diff, 1.0)
        self.assertGreater(sum(abs(a - b) for a, b in zip(e1, e_neg)), 5.0)

    def test_swiglu_projector_dims_and_prefix(self):
        import sys
        sys.path.insert(0, str(WORKSPACE))
        import native_3dgs_llm as n3d
        self.assertEqual(n3d.UNI3D_FEAT_DIM, 1024)
        self.assertEqual(n3d.SEM_INPUT_DIM, 1030)
        self.assertEqual(n3d.POS_INPUT_DIM, 150)
        self.assertEqual(n3d.PROJECTOR_INPUT_DIM, 1180)
        self.assertEqual(n3d.QWEN3_4B_HIDDEN_DIM, 2560)
        pref = n3d.build_scene_prefix(4)
        self.assertIn(n3d.SCENE_START_TOKEN, pref)
        self.assertIn(n3d.SCENE_END_TOKEN, pref)
        self.assertEqual(pref.count(n3d.OBJ_SEM_TOKEN), 4)
        self.assertEqual(pref.count(n3d.OBJ_POS_TOKEN), 4)
        self.assertIn(f"[0]{n3d.OBJ_SEM_TOKEN}{n3d.OBJ_POS_TOKEN}", pref)
        # Octant +Z-up sanity: standing at origin facing +Y, (-1, 1, 0) is front-left
        rel = n3d.compute_octant_relation_zup([0, 0, 0], [0, 2, 0], [-1, 1, 0])
        self.assertEqual(rel["octant"], "front-left")
        self.assertLess(rel["bearing_deg"], 0.0)

    def test_v3_leakage_guard(self):
        import sys
        sys.path.insert(0, str(WORKSPACE))
        import native_3dgs_llm as n3d
        n3d.assert_zero_leakage(["scene0001_00", "room_3dgs"], ["scene0002_00"], ["presello_room", "my_room"])
        with self.assertRaises(AssertionError):
            n3d.assert_zero_leakage(["presello_room", "scene0001_00"], [], ["presello_room"])
        with self.assertRaises(AssertionError):
            n3d.assert_zero_leakage(["scene0001_00"], ["scene0001_00"], [])

    def test_v3_2_unit_cube_normalization(self):
        import sys
        sys.path.insert(0, str(WORKSPACE))
        import native_3dgs_llm as n3d
        raw = [
            [0.0, 0.0, 0.5, 1.0, 0.6, 0.8],
            [2.4, -1.2, 0.4, 0.8, 0.8, 0.7],
            [-1.8, 2.0, 0.9, 0.4, 0.4, 1.2],
        ]
        norm, center, scale = n3d.normalize_scene_geom_6d_py(raw)
        self.assertGreater(scale, 1.0)
        # All box corners strictly inside [-1, 1]^3
        for g in norm:
            for ax in range(3):
                self.assertLessEqual(abs(g[ax]) + 0.5 * g[ax + 3], 1.0 + 1e-6)
        # Exact bearing invariance (obs=0, face=1, tgt=2)
        r_raw = n3d.compute_octant_relation_zup(raw[0][:3], raw[1][:3], raw[2][:3])
        r_norm = n3d.compute_octant_relation_zup(norm[0][:3], norm[1][:3], norm[2][:3])
        self.assertEqual(r_raw["octant"], r_norm["octant"])
        self.assertAlmostEqual(r_raw["bearing_deg"], r_norm["bearing_deg"], places=1)
        # Exact raw distance recovery & NN ranking invariance
        def d3(a, b): return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))
        d01_raw, d02_raw = d3(raw[0], raw[1]), d3(raw[0], raw[2])
        d01_n, d02_n = d3(norm[0], norm[1]), d3(norm[0], norm[2])
        self.assertAlmostEqual(d01_n * scale, d01_raw, places=5)
        self.assertAlmostEqual(d02_n * scale, d02_raw, places=5)
        self.assertEqual(d01_raw < d02_raw, d01_n < d02_n)

    def test_v3_3a_fusion_toggle_defaults_to_pure_3d(self):
        import sys
        sys.path.insert(0, str(WORKSPACE))
        import native_3dgs_llm as n3d
        self.assertFalse(n3d.USE_2D_CROP_FUSION)
        self.assertEqual(n3d.semantic_input_dim(), 1030)
        self.assertEqual(n3d.semantic_input_dim(False), n3d.SEM_INPUT_DIM)
        self.assertEqual(n3d.semantic_input_dim(True), 1030 + 768)

    def test_v3_3a_eval_guard_and_scoring(self):
        import sys
        sys.path.insert(0, str(WORKSPACE))
        import run_eval_v3_3a as ev
        # Pure-3D mode must reject any 2D render; fused mode must report the real count
        self.assertEqual(ev.enforce_zero_api(0, False)["renders_2d_count"], 0)
        with self.assertRaises(AssertionError):
            ev.enforce_zero_api(1, False)
        fused = ev.enforce_zero_api(49, True)
        self.assertEqual((fused["renders_2d_count"], fused["openrouter_api_calls"], fused["gemini_api_calls"]), (49, 0, 0))
        # Synonyms only affect the secondary metric, never the main grounding score
        row = {"task": "grounding", "question": "What object is [0] and where is it located?", "meta": {"obj_id": 0, "label": "sofa"}}
        sc = ev.score_prediction(row, "[0] is a couch at (0.10, 0.20, 0.30).")
        self.assertFalse(sc["correct"])
        self.assertTrue(sc["synonym_correct"])

    def test_v3_3a_point_augmentation_is_light(self):
        import sys
        sys.path.insert(0, str(WORKSPACE))
        import native_3dgs_llm as n3d
        if n3d.np is None:
            self.skipTest("numpy not installed")
        np = n3d.np
        rng = np.random.default_rng(0)
        xyz, rgb = rng.uniform(-1, 1, (2000, 3)), rng.uniform(0, 1, (2000, 3))
        p, c = n3d.augment_points_3dgs_style(xyz, rgb, seed=3)
        p2, _ = n3d.augment_points_3dgs_style(xyz, rgb, seed=3)
        self.assertTrue(np.array_equal(p, p2))
        self.assertEqual(len(p), len(c))
        self.assertTrue(0.5 * len(xyz) < len(p) < len(xyz))
        self.assertLess(float(np.abs(p).max()), 1.25)
        self.assertTrue(0.0 <= float(c.min()) and float(c.max()) <= 1.0)

    def test_v3_3b_grpo_rewards(self):
        import sys
        sys.path.insert(0, str(WORKSPACE))
        from grpo_rewards import group_advantages, is_ambiguous, score_answer
        dist = {"task": "distance", "question": "What is the 3D Euclidean distance between [2] and [0]?", "meta": {"i": 2, "j": 0, "distance": 0.90}}
        ans = "Distance from [2] (chair) to [0] (bed) is {} units."
        near, edge, far = (score_answer(dist, ans.format(x))["total"] for x in ("0.90", "1.10", "1.90"))
        self.assertAlmostEqual(near, 0.2 + 1.0 + 0.5)
        self.assertAlmostEqual(edge, 0.2 + 0.15 / 0.35)
        self.assertTrue(near > edge > far > 0.2)
        # Broken format, wrong IDs, extra text, or an unfinished answer earn nothing at all
        for bad in ("0.90 units", "Distance from [1] (chair) to [0] (bed) is 0.90 units.", ans.format("0.90") + " Or 1.20 units."):
            self.assertEqual(score_answer(dist, bad)["total"], 0.0)
        self.assertEqual(score_answer(dist, ans.format("0.90"), finished=False)["total"], 0.0)
        persp = {"task": "perspective", "question": "", "meta": {"tgt": 3, "octant": "front-left"}}
        say = "[3] (lamp) is {} (12 o'clock, bearing +1.0 deg)."
        got = [score_answer(persp, say.format(o))["task"] for o in ("front-left", "directly in front", "directly to the left", "front-right")]
        self.assertEqual(got, [1.0, 0.5, 0.5, 0.0])
        near_q = {"task": "nearest", "question": "Which is closer to [4]: [1] or [7]?", "meta": {"query_id": 4, "target_id": 7}}
        self.assertEqual(score_answer(near_q, "[7] (desk) is closer to [4] at 0.30 units (vs 0.90).")["task"], 1.0)
        self.assertEqual(score_answer(near_q, "[1] (desk) is closer to [4] at 0.30 units (vs 0.90).")["task"], 0.0)
        self.assertEqual(score_answer(near_q, "[2] (desk) is closer to [4] at 0.30 units (vs 0.90).")["total"], 0.0)
        find = {"task": "grounding", "question": "Which object ID corresponds to the chair?", "meta": {"obj_id": 1, "label": "chair"}}
        self.assertEqual(score_answer(find, "The chair is [1] at (0.10, -0.20, 0.00).")["task"], 1.0)
        self.assertTrue(is_ambiguous(find, ["bed", "chair", "chair"]))
        self.assertFalse(is_ambiguous(find, ["bed", "chair"]))
        self.assertEqual(group_advantages([0.5] * 4), [0.0] * 4)
        adv = group_advantages([1.2, 0.2, 0.2, 0.2])
        self.assertTrue(adv[0] > 0 > adv[1] and abs(sum(adv)) < 1e-9)

    def test_v3_4_gate_rules(self):
        import sys
        sys.path.insert(0, str(WORKSPACE))
        from gates_v3_4 import direction_gate, distance_gate, swap_gate
        octs = ["directly in front", "front-right", "directly to the left", "back-left"]
        def recs(pred, dist):
            r = [{"task": "perspective", "score": {"pred_oct": pred(i), "gt_oct": octs[i % 4], "correct": pred(i) == octs[i % 4], "adjacent_correct": pred(i) == octs[i % 4]}} for i in range(20)]
            r += [{"task": "distance", "score": {"parsed": True, "pred_norm": dist(i), "gt_norm": 0.1 * i}} for i in range(20)]
            return {"val_scannet": r, "heldout_3dgs": r}
        good, stuck = recs(lambda i: octs[i % 4], lambda i: 0.1 * i + 0.05), recs(lambda i: octs[0], lambda i: 0.9)
        nearly = recs(lambda i: octs[1] if i == 0 else octs[0], lambda i: 0.9)
        self.assertTrue(direction_gate(good, 200)["pass"] and distance_gate(good, 200)["pass"])
        self.assertFalse(direction_gate(stuck, 200)["pass"] or distance_gate(stuck, 200)["pass"])
        self.assertFalse(direction_gate(nearly, 200)["pass"])  # one odd answer out of many is still a collapse
        diag = lambda up: {"per_question": {s: {"task": ["distance"] * 50, "normal": [0.4] * 50, "pos_scrambled": [0.4 + up] * 50} for s in ("val_scannet", "heldout_3dgs")}}
        self.assertTrue(swap_gate(diag(0.2))["pass"])
        self.assertFalse(swap_gate(diag(0.1))["pass"])  # beats ScanNet val's bar but not the held-out one

    def test_v3_4_results_and_safe_defaults(self):
        r = json.loads((WORKSPACE / "results" / "v3_4_eval_results.json").read_text(encoding="utf-8"))
        for k in ("v3_3c_eval", "v3_4_eval"):
            self.assertEqual((r[k]["safety_post"]["openrouter_api_calls"], r[k]["safety_post"]["gemini_api_calls"]), (0, 0))
        g = r["gates"]["v3_4"]
        self.assertEqual([g[k]["pass"] for k in ("token_swap", "direction_collapse", "shuffled_distance")], [True, False, True])
        cfg = r["v3_4_training"]["stage2"]
        self.assertEqual((cfg["projector_dtype"], cfg["lambda_coord"], cfg["model_id"]), ("fp32", 10.0, "Qwen/Qwen3-0.6B"))
        src = (WORKSPACE / "run_train_v3_3a.py").read_text(encoding="utf-8")
        self.assertIn('"--lambda_coord", type=float, default=0.0', src)  # the old recipe stays the default

    def test_v3_5_worked_directions(self):
        import random, re, sys
        sys.path.insert(0, str(WORKSPACE))
        from native_3dgs_llm import compute_octant_relation_zup
        from run_eval_v3_3a import score_prediction
        from worked_directions_v3_5 import worked_answer
        rng = random.Random(0)
        for _ in range(2000):
            xyz = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(3)]
            rel = compute_octant_relation_zup(*xyz)
            row = {"task": "perspective", "question": "If I stand at [0] facing [1], where is [2] relative to me?",
                   "answer": f"[2] (chair) is {rel['octant']} ({rel['clock_direction']}, bearing {rel['bearing_deg']:+.1f} deg).",
                   "meta": {"obs": 0, "face": 1, "tgt": 2, "octant": rel["octant"], "bearing_deg": rel["bearing_deg"]}}
            for style in ("short", "steps"):
                a = worked_answer(row, xyz, style)
                s = score_prediction(row, a)
                self.assertTrue(s["correct"] and s["bearing_err"] <= 0.51, a)
                self.assertTrue(a.endswith(f"is {rel['octant']}."))  # the working comes first, the direction last
            facing, target, bearing = map(int, re.findall(r"(?:heading|Bearing) (-?\d+) deg", a))
            self.assertEqual((facing - target - bearing) % 360, 0)

    def test_v3_5_strict_gates(self):
        import sys
        sys.path.insert(0, str(WORKSPACE))
        from gates_v3_5 import swap_without_direction
        def diag(direction, other):
            q = {"task": ["perspective"] * 40 + ["distance"] * 40, "normal": [0.4] * 80, "pos_scrambled": [0.4 + direction] * 40 + [0.4 + other] * 40}
            return {"per_question": {"val_scannet": q, "heldout_3dgs": q}}
        ref = diag(0.0, 0.1)
        self.assertTrue(swap_without_direction(diag(0.0, 0.2), ref)["pass"])
        self.assertFalse(swap_without_direction(diag(5.0, 0.05), ref)["pass"])  # coordinates in direction answers cannot carry the gate

    def test_v3_5_results(self):
        r = json.loads((WORKSPACE / "results" / "v3_5_eval_results.json").read_text(encoding="utf-8"))
        safe = r["v3_5_eval"]["safety_post"]
        self.assertEqual((safe["openrouter_api_calls"], safe["gemini_api_calls"]), (0, 0))
        self.assertTrue(r["gates"]["v3_5"]["all_pass"] and r["gates"]["v3_5"]["all_pass_strict"])
        self.assertFalse(r["gates"]["v3_4"]["all_pass_strict"])
        p = {k: v["dev_fresh"]["exact"] for k, v in r["style_pilots"].items()}
        self.assertGreater(p["v3_5_steps"] - p["v3_5_short"], 0.03)  # the pre-set rule for choosing the longer format

    def test_v3_6_results(self):
        r = json.loads((WORKSPACE / "results" / "v3_6_eval_results.json").read_text(encoding="utf-8"))
        safe, cfg = r["v3_6_eval"]["safety_post"], r["v3_6_training"]["stage2"]
        self.assertEqual((safe["openrouter_api_calls"], safe["gemini_api_calls"]), (0, 0))
        self.assertEqual((cfg["model_id"], cfg["projector_dtype"], cfg["lambda_coord"], cfg["total_opt_steps"]), ("Qwen/Qwen3-4B", "fp32", 10.0, 1000))
        self.assertTrue(r["gates"]["v3_6"]["all_pass_strict"] and r["gates"]["v3_6"]["swap_without_direction_vs_v3_3a"]["pass"])
        self.assertFalse(r["gates"]["v3_3a"]["all_pass"])
        p = r["heldout_distance_by_pair"]
        self.assertEqual((p["with_low_object"]["within_025"], p["all_other"]["within_025"], p["all_other"]["n"]), (0, 15, 15))

    def test_v3_7_color_results(self):
        r = json.loads((WORKSPACE / "results" / "v3_7_color_results.json").read_text(encoding="utf-8"))
        for v in r["verdicts"].values():  # recompute the pre-set rule from the stored numbers
            self.assertEqual(v["is_a_cause"], v["new"] - v["old"] >= 0.05 and v["p"] < 0.05 and v["new"] > v["bar"])
            self.assertFalse(v["is_a_cause"])
        self.assertEqual({(m["new_train"]["n"], m["val"]["n"]) for m in r["models"].values()}, {(1223, 77)})
        self.assertEqual([r["training"][k]["use_2d_crop_fusion"] for k in ("no_crop", "no_crop_no_aug")], [False, False])
        self.assertEqual([r["training"][k]["aug_prob"] for k in ("no_crop", "no_crop_no_aug")], [0.3, 0.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
