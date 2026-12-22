"""
test_v3_6_tools_cpu.py - CPU tests for verify_worked_math.py and speed_v3_6.py. No GPU, vLLM, network or checkpoint needed.

  python -m pytest test_v3_6_tools_cpu.py -q        (needs pytest; the few tests that need torch are skipped without it)
"""
import ast
import copy
import json
import math
import random
import subprocess
import sys
import types
from pathlib import Path

import pytest

import speed_v3_6 as sp
import verify_worked_math as vm
from native_3dgs_llm import compute_octant_relation_zup
from worked_directions_v3_5 import worked_answer

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "v3_5_eval_results.json"


def ask(xyz, label="chair"):
    """A question about objects 0 (observer), 1 (facing) and 2 (target), with its reference answer as the prediction."""
    rel = compute_octant_relation_zup(*xyz)
    old = f"[2] ({label}) is {rel['octant']} ({rel['clock_direction']}, bearing {rel['bearing_deg']:+.1f} deg)."
    row = {"answer": old, "meta": {"obs": 0, "face": 1, "tgt": 2, "octant": rel["octant"], "bearing_deg": rel["bearing_deg"]}}
    return {"scene_id": "s", "question": "If I stand at [0] facing [1], where is [2] relative to me?", "gt": old, "pred": worked_answer(row, xyz, "steps")}


def at_bearing(deg, r=0.8):
    a = math.radians(-deg)
    return [[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [r * math.cos(a), r * math.sin(a), 0.0]]


def said(true_xyz, pred_xyz):
    """The model works flawlessly, but on the wrong room."""
    return {**ask(true_xyz), "pred": ask(pred_xyz)["pred"]}


def bucket(q, *a):
    return vm.classify(q, *a)["bucket"]


RIGHT = ask(at_bearing(90))  # ... Facing (0.80, 0.00) heading 0 deg. Target (0.00, -0.80) heading -90 deg. Bearing 90 deg, 3 o'clock: ... directly to the right.
edit = lambda *pairs: {**RIGHT, "pred": __import__("functools").reduce(lambda s, p: _swap(s, *p), pairs, RIGHT["pred"])}


def _swap(s, old, new):
    assert s.count(old) == 1, (old, s)
    return s.replace(old, new)


# ---------------------------------------------------------------- the real v3.5 answers

@pytest.fixture(scope="module")
def real():
    return json.loads(RESULTS.read_text())


def test_real_answers_match_the_v3_5_report(real):
    """Report section 5: 44 of 50 right, 4 misses near a boundary, 2 with objects about 0.02 apart."""
    res = vm.analyze(real)
    total = {b: sum(s["buckets"][b] for s in res["splits"].values()) for b in vm.BUCKETS}
    assert {k: v for k, v in total.items() if v} == {"exact_correct": 44, "boundary_rounding_miss": 4, "tiny_baseline_miss": 2}
    assert {s: (v["n"], v["buckets"]["exact_correct"]) for s, v in res["splits"].items()} == {"heldout_3dgs": (18, 16), "val_scannet": (32, 28)}
    tiny = [q for v in res["questions"].values() for q in v if q["bucket"] == "tiny_baseline_miss"]
    assert [q["shortest_baseline"] for q in tiny] == [0.02, 0.02]


def test_real_answers_agree_with_the_evaluator(real):
    for name in ("v3_4", "v3_5"):
        res = vm.analyze(real, name)
        for split, stored in res["splits"].items():
            acc = real[f"{name}_eval"][f"{split}_metrics"]["perspective_exact_acc"]
            assert stored["evaluator_correct"] / stored["n"] == pytest.approx(acc, abs=1e-4)


def test_real_right_answers_with_wrong_subtraction_are_flagged(real):
    res = vm.analyze(real)
    lucky = [q for v in res["questions"].values() for q in v if q["bucket"] == "exact_correct" and q["broken_steps"]]
    assert [q["broken_steps"] for q in lucky] == [["bearing_sub_error"]] * 2
    assert "heading 16 deg" in lucky[0]["pred"] and "heading -146 deg" in lucky[0]["pred"] and "Bearing -162 deg" in lucky[0]["pred"]  # 16 + 146 = +162


def test_v3_4_answers_are_the_old_format(real):
    assert all(v["unreadable"] == {"old_one_line_format": v["n"]} for v in vm.analyze(real, "v3_4")["splits"].values())


# ---------------------------------------------------------------- one test per bucket

def test_reference_answers_are_correct_with_no_broken_step():
    rng = random.Random(0)
    for spread in (1.0, 0.1, 0.02):
        for _ in range(2000):
            xyz = [[rng.uniform(-spread, spread) for _ in range(3)] for _ in range(3)]
            r = vm.classify(ask(xyz), [p[:2] for p in xyz])
            assert r["bucket"] == "exact_correct" and r["broken_steps"] == [] and r["max_coord_err"] < 0.008, r


@pytest.mark.parametrize("text,kind", [
    ("", "empty"), ("The chair is on the right.", "malformed"), ("[2] (chair) is directly to the right (3 o'clock, bearing +90.0 deg).", "old_one_line_format"),
    (RIGHT["pred"] + " Or directly behind.", "malformed"), (RIGHT["pred"].replace("Target", "Goal"), "malformed"),
])
def test_unreadable_answers(text, kind):
    r = vm.classify({**RIGHT, "pred": text})
    assert (r["bucket"], r["detail"]) == ("format_or_parse_error", kind)


def test_every_truncation_is_a_format_error():
    for n in range(len(RIGHT["pred"])):
        r = vm.classify({**RIGHT, "pred": RIGHT["pred"][:n]})
        assert r["bucket"] == "format_or_parse_error"
        if n > 10:
            assert r["detail"] == "truncated", RIGHT["pred"][:n]


@pytest.mark.parametrize("old,new", [("[0] at", "[5] at"), ("[2] at", "[1] at"), (": [2] (", ": [1] (")])
def test_wrong_ids(old, new):
    assert bucket(edit((old, new))) == "label_or_id_mismatch"  # even though the direction word is right


def test_wrong_name_is_a_flag_and_not_a_bucket():
    r = vm.classify(edit(("(chair)", "(window)")))
    assert (r["bucket"], r["wrong_name"]) == ("exact_correct", True)


@pytest.mark.parametrize("pairs,want", [
    ([("Target (0.00, -0.80) heading -90 deg. Bearing 90 deg, 3 o'clock", "Target (0.80, 0.00) heading 0 deg. Bearing 0 deg, 12 o'clock"), ("directly to the right", "directly in front")], "vector_offset_error"),
    ([("heading -90 deg. Bearing 90 deg, 3 o'clock", "heading 0 deg. Bearing 0 deg, 12 o'clock"), ("directly to the right", "directly in front")], "heading_atan2_error"),
    ([("Bearing 90 deg, 3 o'clock", "Bearing -90 deg, 9 o'clock"), ("directly to the right", "directly to the left")], "bearing_sub_error"),
    ([("3 o'clock", "9 o'clock"), ("directly to the right", "directly to the left")], "clock_lookup_error"),
    ([("directly to the right", "directly to the left")], "octant_lookup_error"),
])
def test_each_step_error_is_blamed_on_the_first_broken_step(pairs, want):
    r = vm.classify(edit(*pairs))
    assert r["bucket"] == want == r["broken_steps"][0]


@pytest.mark.parametrize("true,pred,want", [
    (66.7, 73, "boundary_rounding_miss"), (-104.5, -113, "boundary_rounding_miss"), (22, 24, "boundary_rounding_miss"),
    (45, 69, "coord_error"),      # crossed a line, but 24 deg off is not rounding
    (20, 100, "coord_error"),     # not the direction next door
    (24, 70, "coord_error"),      # the true bearing is near a line, but not the one that was crossed
    (157, 159, "boundary_rounding_miss"), (-157, -159, "boundary_rounding_miss"),
])
def test_boundary_miss_needs_a_near_line_and_a_small_error(true, pred, want):
    assert bucket(said(at_bearing(true), at_bearing(pred))) == want


def test_boundary_limit_is_exactly_8_degrees():
    assert vm.is_boundary_miss("front-right", 59.5, "directly to the right", 75.5)
    assert not vm.is_boundary_miss("front-right", 59.4, "directly to the right", 75.6)
    assert not vm.is_boundary_miss("front-right", 24, "back-left", 24)               # the word is not the direction next door
    assert vm.is_boundary_miss("back-right", 156, "directly behind", -179) is False  # near the line but 25 deg off
    assert vm.is_boundary_miss("directly behind", -170, "back-left", -157)           # the line at -157.5, reached from behind


@pytest.mark.parametrize("which", ["facing", "target"])
def test_tiny_baseline(which):
    near, far = [0.02, 0.0, 0.0], [0.0, -0.8, 0.0]
    true = [[0.0, 0.0, 0.0], near, far] if which == "facing" else [[0.0, 0.0, 0.0], far, near]
    slip = copy.deepcopy(true); slip[1 if which == "facing" else 2] = [0.0, 0.02, 0.0]
    q = said(true, slip)
    assert bucket(q) == "tiny_baseline_miss"
    assert bucket({**q, "pred": q["gt"]}) == "format_or_parse_error"  # format is checked first


def test_tiny_baseline_limit_and_true_positions():
    pair = lambda d: said([[0.0, 0.0, 0.0], [d, 0.0, 0.0], [0.0, -0.8, 0.0]], [[0.0, 0.0, 0.0], [0.0, d, 0.0], [0.0, -0.8, 0.0]])
    assert (bucket(pair(0.04)), bucket(pair(0.05))) == ("tiny_baseline_miss", "coord_error")
    assert bucket(pair(0.05), [(0, 0), (0.03, 0), (0, -0.8)]) == "tiny_baseline_miss"  # really tiny, although the model wrote 0.05


def test_tiny_baseline_comes_before_step_errors():
    q = ask([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, -0.8, 0.0]])
    q["pred"] = _swap(q["pred"], "directly to the right", "directly to the left")
    r = vm.classify(q)
    assert r["bucket"] == "tiny_baseline_miss" and r["broken_steps"] == ["octant_lookup_error"]


def test_coord_error_says_how_it_knows():
    true = at_bearing(90)
    q, xy = said(true, at_bearing(0)), [p[:2] for p in true]
    assert vm.classify(q)["detail"].startswith("inferred")
    r = vm.classify(q, xy)
    assert (r["bucket"], r["detail"]) == ("coord_error", "measured") and r["max_coord_err"] == pytest.approx(math.hypot(0.8, 0.8), abs=1e-3)


# ---------------------------------------------------------------- angles that wrap around

def test_angles_wrap():
    assert [vm.angle_gap(*x) for x in ((179, -179), (-180, 180), (0, 360), (90, -90), (-170, 165))] == [2, 0, 0, 180, 25]
    for i in range(-1800, 1801):
        ang = i / 10 + 0.03
        rel = compute_octant_relation_zup(*at_bearing(ang))
        assert (vm.bearing_octant(ang), f"{vm.bearing_clock(ang)} o'clock") == (rel["octant"], rel["clock_direction"]), ang


@pytest.mark.parametrize("true,pred", [(180, 180), (179, -179), (-179, 179), (-175, 170)])
def test_directly_behind_is_one_direction_on_both_sides_of_180(true, pred):
    r = vm.classify(said(at_bearing(true), at_bearing(pred)))
    assert r["bucket"] == "exact_correct" and r["broken_steps"] == [] and r["bearing_err"] <= 15


def test_minus_180_equals_plus_180():
    q = ask(at_bearing(180))
    q["pred"] = _swap(q["pred"], "Bearing 180", "Bearing -180")
    assert vm.classify(q)["broken_steps"] == []


def test_heading_subtraction_across_180():
    p = lambda d: [math.cos(math.radians(d)), math.sin(math.radians(d)), 0.0]
    q = ask([[0.0, 0.0, 0.0], p(170), p(-170)])
    assert "Bearing -20 deg" in q["pred"] and vm.classify(q)["broken_steps"] == []


# ---------------------------------------------------------------- input, output, true positions

def test_every_answer_gets_exactly_one_known_bucket():
    """Scramble real answers at random: nothing crashes and the counts always add up."""
    rng, data = random.Random(1), json.loads(RESULTS.read_text())
    for v in data["per_question"].values():
        for r in v:
            s = list(r["v3_5"])
            for _ in range(rng.randint(0, 3)):
                s[rng.randrange(len(s))] = rng.choice("0123456789-.")
            r["v3_5"] = "".join(s)
    for v in vm.analyze(data)["splits"].values():
        assert sum(v["buckets"].values()) == v["n"] and set(v["buckets"]) == set(vm.BUCKETS)


def test_cli_writes_json_and_never_the_input(tmp_path, capsys):
    before, out = RESULTS.read_bytes(), tmp_path / "o.json"
    vm.main([str(RESULTS), "--out_json", str(out), "--show_misses"])
    text = capsys.readouterr().out
    assert "| exact_correct | 16 | 28 | 44 |" in text and "| **All questions** | 18 | 32 | 50 |" in text and text.count("TRUE ") == 6
    saved = json.loads(out.read_text())
    assert sum(map(len, saved["questions"].values())) == 50 and all(q["bucket"] in vm.BUCKETS for v in saved["questions"].values() for q in v)
    with pytest.raises(SystemExit):
        vm.main([str(RESULTS), "--out_json", str(RESULTS)])
    with pytest.raises(SystemExit, match="v9"):
        vm.main([str(RESULTS), "--key", "v9"])
    assert RESULTS.read_bytes() == before


def test_verifier_needs_only_the_standard_library():
    code = "import sys, verify_worked_math as v; v.main(['results/v3_5_eval_results.json']); assert not {'torch','numpy','native_3dgs_llm'} & set(sys.modules)"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True)


def make_dataset():
    """Three objects per scene, with two different shuffles behind the same question text."""
    geom = [[0.0, 0.0, 0.0, 0.1, 0.1, 0.1], [0.6, 0.1, 0.0, 0.1, 0.1, 0.1], [-0.2, -0.7, 0.0, 0.1, 0.1, 0.1]]
    rows, qs = [], []
    for perm, yaw in (([0, 1, 2], 0.0), ([2, 0, 1], 90.0)):
        a = math.radians(yaw)
        xyz = [[math.cos(a) * geom[k][0] - math.sin(a) * geom[k][1], math.sin(a) * geom[k][0] + math.cos(a) * geom[k][1], 0.0] for k in perm]
        q = ask(xyz)
        rows.append({"scene_id": "s", "task": "perspective", "question": q["question"], "perm": perm, "yaw_deg": yaw})
        qs.append((q, xyz))
    return geom, rows, qs


def test_true_positions_pick_the_right_shuffle_and_reject_the_wrong_dataset():
    geom, rows, qs = make_dataset()
    pos = vm.TruePositions(rows, {"s": {"geom_6d": geom}})
    for q, xyz in qs:
        assert all(math.dist(a, b[:2]) < 1e-9 for a, b in zip(pos(q), xyz))
        assert vm.classify(q, pos(q))["max_coord_err"] < 0.008
    with pytest.raises(ValueError, match="wrong --dataset_dir"):
        pos(ask(at_bearing(10)))


def test_dataset_dir_end_to_end(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    geom, rows, qs = make_dataset()
    torch.save({"s": {"geom_6d": torch.tensor(geom)}}, tmp_path / "scene_features.pt")
    (tmp_path / "val_scannet.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "test_heldout_3dgs.jsonl").write_text("")
    f = tmp_path / "e.json"
    f.write_text(json.dumps({"records": {"val_scannet": [{"scene_id": "s", "task": "perspective", "question": q["question"], "gt_answer": q["gt"], "pred_answer": q["pred"]} for q, _ in qs]}}))
    assert vm.main([str(f), "--dataset_dir", str(tmp_path)])["splits"]["val_scannet"]["buckets"]["exact_correct"] == 2
    assert "true positions used" in capsys.readouterr().out


# ---------------------------------------------------------------- speed_v3_6.py

def run_args(*x):
    return sp.parse_args(["run", "--quant", "fp8_vllm", "--work", "w", *x])


@pytest.fixture(scope="module")
def splits(real):
    """The 240 committed questions, dressed up as dataset rows. Scene sizes are made up."""
    out = {}
    for s in ("heldout_3dgs", "val_scannet"):
        out[s] = [{"scene_id": r["scene_id"], "task": r["task"], "question": r["question"], "answer": r["gt"], "perm": list(range(22)), "yaw_deg": 0.0,
                   "meta": META[r["task"]], "said": r["v3_5"]} for r in real["per_question"][s]]
    return out


META = {"grounding": {"obj_id": 0, "label": "chair"}, "distance": {"distance": 0.5}, "nearest": {"target_id": 1, "query_id": 0},
        "perspective": {"octant": "directly in front", "bearing_deg": 0.0}, "color": {"color": "red"}}


def test_default_limits_and_routing():
    a = run_args()
    assert {t: sp.cap_for(t, a) for t in sp.TASKS} == {"grounding": 56, "distance": 56, "nearest": 56, "color": 56, "perspective": 180}
    b = run_args("--max_new", "40", "--max_new_direction", "200")
    assert (sp.cap_for("distance", b), sp.cap_for("perspective", b), b.name) == (40, 200, "fp8_vllm")


@pytest.mark.parametrize("argv", [
    ["run", "--work", "w"], ["prepare", "--work", "w"], ["run", "--quant", "fp8_vllm"], ["run", "--quant", "nf4", "--work", "w"], ["bench", "--work", "w"],
    ["run", "--quant", "bf16_hf", "--work", "w", "--max_new", "0"], ["run", "--quant", "bf16_hf", "--work", "w", "--max_new_direction", "2000"],
    ["run", "--quant", "bf16_vllm", "--work", "w", "--gpu_util", "1.5"],
])
def test_bad_arguments_are_refused(argv):
    with pytest.raises(SystemExit) as e:
        sp.parse_args(argv)
    assert e.value.code == 2


def test_all_four_quant_choices():
    assert {q: sp.QUANTS[q] for q in ("bf16_hf", "bf16_vllm", "fp8_vllm", "w4_vllm")} == sp.QUANTS
    assert sp.QUANTS["fp8_vllm"] == ("vllm", "merged", "fp8") and sp.QUANTS["w4_vllm"][1] == "merged_w4"


def test_latency_stats_match_speed_v3_3c():
    """speed_v3_3c.py runs on import, so its stats() is lifted from the source."""
    src = ast.parse((ROOT / "speed_v3_3c.py").read_text())
    fn = next(n for n in src.body if isinstance(n, ast.FunctionDef) and n.name == "stats")
    ns = {"statistics": __import__("statistics")}
    exec(compile(ast.Module([fn], []), "speed_v3_3c.py", "exec"), ns)
    rng = random.Random(0)
    for n in (1, 2, 19, 20, 240):
        ms = [rng.uniform(1, 5000) for _ in range(n)]
        assert sp.latency_stats(ms) == ns["stats"](ms)


def test_every_question_is_asked_with_its_own_limit(splits, capsys):
    rows = [r for v in splits.values() for r in v]
    calls = []

    def engine(i, cap):
        calls.append((i, cap))
        return rows[i]["said"], cap if i == 3 else 20, i == 3

    a = run_args()
    recs = sp.time_questions(splits, list(range(240)), engine, a)
    warm, timed = calls[:-240], calls[-240:]
    assert timed == [(i, 180 if r["task"] == "perspective" else 56) for i, r in enumerate(rows)]
    assert {c for _, c in warm} == {56, 180}
    assert [(r["question"], r["pred_answer"]) for v in recs.values() for r in v] == [(r["question"], r["said"]) for r in rows]
    res = sp.build_report(a, recs, {})
    assert res["speed"]["overall"]["cut_off"] == 1 and "WARNING: 1 answers hit their limit" in capsys.readouterr().out
    assert {k: v["n"] for k, v in res["speed"].items()} == {"overall": 240, "short_answers": 190, "grounding": 50, "distance": 54, "nearest": 46, "perspective": 50, "color": 40}


def test_summary_numbers():
    rec = lambda t, ms, n, cut=False: {"task": t, "latency_ms": ms, "n_tokens": n, "cut_off": cut}
    s = sp.summarize([rec("distance", 100, 25), rec("color", 300, 15), rec("perspective", 1000, 110), rec("perspective", 2000, 180, True)])
    assert s["short_answers"] == {"n": 2, "mean_ms": 200, "median_ms": 200, "p95_ms": 100, "mean_tokens": 20, "max_tokens": 25, "tokens_per_s": 100.0, "cut_off": 0}
    assert (s["perspective"]["mean_ms"], s["perspective"]["tokens_per_s"], s["perspective"]["cut_off"]) == (1500, 96.7, 1)
    assert s["overall"]["n"] == 4 and "nearest" not in s


def test_saved_report_works_with_the_other_tools(tmp_path, real, capsys):
    """Accuracy equals the committed evaluation, and the maths check on the saved file gives the known 44 / 4 / 2."""
    recs = {}
    for s, v in real["per_question"].items():
        recs[s] = []
        for r in v:
            meta = dict(META[r["task"]])
            if r["task"] == "perspective":
                meta = {"octant": vm.extract_octant(r["gt"]), "bearing_deg": vm.extract_bearing_deg(r["gt"])}
            row = {"task": r["task"], "question": r["question"], "meta": meta}
            recs[s].append({"scene_id": r["scene_id"], **row, "gt_answer": r["gt"], "pred_answer": r["v3_5"], "score": sp.score_prediction(row, r["v3_5"]), "latency_ms": 10.0, "n_tokens": 20, "cut_off": False})
    a = sp.parse_args(["run", "--quant", "bf16_hf", "--work", str(tmp_path), "--dataset_dir", str(tmp_path / "none"), "--verify_math"])
    saved = json.loads(sp.save_report(a, sp.build_report(a, recs, {})).read_text())
    for s in recs:
        assert saved["accuracy"][s]["perspective_exact_acc"] == real["v3_5_eval"][f"{s}_metrics"]["perspective_exact_acc"]
    count = lambda res: {b: n for b in vm.BUCKETS if (n := sum(v["buckets"][b] for v in res["splits"].values()))}
    assert count(saved["worked_math"]) == count(vm.analyze(saved)) == {"exact_correct": 44, "boundary_rounding_miss": 4, "tiny_baseline_miss": 2}
    assert len(saved["texts"]) == 240 and {"name", "mean_ms", "median_ms", "p95_ms", "mean_tokens"} <= set(saved)  # read by speed_v3_3c.py score
    assert "Direction answers: bf16_hf" in capsys.readouterr().out


def test_failed_maths_check_keeps_the_timings(tmp_path, monkeypatch):
    a = sp.parse_args(["run", "--quant", "bf16_hf", "--work", str(tmp_path), "--verify_math"])
    monkeypatch.setattr(vm, "analyze", lambda *x, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        sp.save_report(a, {"mean_ms": 1})
    assert json.loads((tmp_path / "bf16_hf.json").read_text()) == {"mean_ms": 1}


def test_row_checks(splits):
    a = run_args()
    assert 200 < sp.check_rows(splits, a) <= sp.MAX_MODEL_LEN
    row = splits["val_scannet"][0]
    for bad, msg in (({"perm": [0, 0, 1]}, "shuffle"), ({"perm": [0]}, "not in the scene"), ({"task": "poetry"}, "unknown task"), ({"perm": list(range(200))}, "over the limit")):
        with pytest.raises(ValueError, match=msg):
            sp.check_rows({"x": [{**row, "question": "What is the 3D Euclidean distance between [1] and [2]?", **bad}]}, a)
    with pytest.raises(ValueError, match="missing"):
        sp.check_rows({"x": [{k: v for k, v in row.items() if k != "yaw_deg"}]}, a)


def write_dataset(d, splits):
    d.mkdir()
    for name, s in (("test_heldout_3dgs.jsonl", "heldout_3dgs"), ("val_scannet.jsonl", "val_scannet")):
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in splits[s]))
    return d


def test_dry_run_on_a_dataset(tmp_path, splits, capsys):
    d = write_dataset(tmp_path / "data", splits)
    out = sp.main(["run", "--quant", "w4_vllm", "--work", str(tmp_path), "--dataset_dir", str(d), "--dry_run"])
    text = capsys.readouterr().out
    assert out["routing"]["perspective"] == {"n": 50, "limit": 180} and out["routing"]["distance"] == {"n": 54, "limit": 56}
    assert "Prompts: OK" in text and "DRY_RUN_OK" in text and any(m.endswith("merged_w4/config.json") for m in out["missing"])
    with pytest.raises(SystemExit, match="does not exist"):
        sp.main(["run", "--quant", "w4_vllm", "--work", "w", "--dataset_dir", str(tmp_path / "nope"), "--dry_run"])


def test_dry_run_loads_neither_vllm_nor_cuda(tmp_path):
    code = ("import sys, speed_v3_6 as s; s.main(['run','--quant','fp8_vllm','--work',sys.argv[1],'--dry_run']); "
            "t = sys.modules.get('torch'); assert 'vllm' not in sys.modules and not (t and t.cuda.is_initialized())")
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "w")], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    assert "DRY_RUN_OK" in out and not (tmp_path / "w").exists()


def test_real_run_stops_early_when_files_are_missing(tmp_path):
    with pytest.raises(SystemExit, match="prepare"):
        sp.main(["run", "--quant", "bf16_vllm", "--work", str(tmp_path)])


def test_feature_shapes(splits):
    scene = lambda n, w=1024: {k: types.SimpleNamespace(shape=(n, d)) for k, d in (("uni3d", w), ("color_6d", 6), ("geom_6d", 6))}
    ids = {r["scene_id"] for v in splits.values() for r in v}
    sp.check_features({i: scene(22) for i in ids}, splits, False)
    for bad in (scene(21), scene(22, 512)):
        with pytest.raises(ValueError, match="uni3d"):
            sp.check_features({i: bad for i in ids}, splits, False)


def test_vllm_engine_passes_the_limit_and_reports_cut_offs(monkeypatch):
    """A stand-in for vLLM records how it is called. It does not prove that the real vLLM accepts these arguments."""
    seen = {}

    class LLM:
        def __init__(self, **k): seen["init"] = k
        def generate(self, prompt, params, use_tqdm):
            n = min(100, params["max_tokens"])
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text=" hi ", token_ids=[1] * n, finish_reason="length" if n < 100 else "stop")])]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=lambda **k: k))
    one = sp.vllm_engine(Path("m"), 7, "fp8", 0.5)
    assert one("e", 56) == ("hi", 56, True) and one("e", 180) == ("hi", 100, False)
    assert seen["init"]["quantization"] == "fp8" and seen["init"]["gpu_memory_utilization"] == 0.5 and seen["init"]["enable_prompt_embeds"]
    sp.vllm_engine(Path("m"), 7, "", 0.5)
    assert "quantization" not in seen["init"]


def test_hf_engine_on_a_tiny_model(monkeypatch):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    torch.manual_seed(0)
    llm = tf.Qwen3ForCausalLM(tf.Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                            bos_token_id=None, eos_token_id=None))
    monkeypatch.setattr(tf.AutoModelForCausalLM, "from_pretrained", lambda *x, **k: llm)
    monkeypatch.setattr(tf.AutoTokenizer, "from_pretrained", lambda *x, **k: types.SimpleNamespace(pad_token_id=0, decode=lambda o, skip_special_tokens: f" {o} "))
    e = torch.randn(5, 16)
    text, n, cut = sp.hf_engine(Path("m"), 999)(e, 12)
    ids = ast.literal_eval(text)
    assert (len(ids), n, cut) == (12, 12, True)
    stop = ids[3]
    first = ids.index(stop) + 1
    assert sp.hf_engine(Path("m"), stop)(e, 12)[1:] == (first, False)
