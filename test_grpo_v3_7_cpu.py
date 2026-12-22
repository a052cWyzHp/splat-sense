"""
test_grpo_v3_7_cpu.py - CPU tests for the v3.7 GRPO rewards and trainer. No GPU, network, API or real checkpoint needed.

  pip install pytest numpy torch transformers peft     (reward tests need only pytest; the rest are skipped without torch)
  python -m pytest test_grpo_v3_7_cpu.py -q

The trainer tests run the real main() on a tiny random Qwen3 model. Its answers are scripted, because an untrained model never
writes a valid one. They prove the plumbing (loading, updates, resume, saving), not that GRPO improves v3.6.
"""
import json
import math
import random
from pathlib import Path

import pytest

import grpo_rewards as gr
from native_3dgs_llm import compute_octant_relation_zup
from run_eval_v3_3a import OCTANTS, score_prediction
from worked_directions_v3_5 import worked_answer

ROOT = Path(__file__).resolve().parent
QUESTION = "If I stand at [{}] facing [{}], where is [{}] relative to me?"


def make_row(xyz, ids=(0, 1, 2), true_xy=True, label="chair"):
    o, f, t = ids
    rel = compute_octant_relation_zup(xyz[o], xyz[f], xyz[t])
    row = {"task": "perspective", "question": QUESTION.format(o, f, t),
           "answer": f"[{t}] ({label}) is {rel['octant']} ({rel['clock_direction']}, bearing {rel['bearing_deg']:+.1f} deg).",
           "meta": {"obs": o, "face": f, "tgt": t, "octant": rel["octant"], "bearing_deg": rel["bearing_deg"]}}
    row["answer"] = worked_answer(row, xyz, "steps")
    if true_xy:
        row["true_xy"] = [p[:2] for p in xyz]
    return row


# Observer at the origin facing +x; the target is on the right. Exact bearing: 90 deg.
RIGHT = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, -0.5, 0.0]]


@pytest.fixture
def row():
    return make_row(RIGHT)


def at_bearing(deg):
    """Observer at the origin facing +x, with the target at the given bearing (clockwise is positive)."""
    a = math.radians(-deg)
    return [[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.8 * math.cos(a), 0.8 * math.sin(a), 0.0]]


# ---------------------------------------------------------------- valid answers

def test_example_answer_is_the_expected_text(row):
    assert row["answer"] == ("[0] at (0.00, 0.00), [1] at (0.50, 0.00), [2] at (0.00, -0.50). Facing (0.50, 0.00) heading 0 deg. "
                             "Target (0.00, -0.50) heading -90 deg. Bearing 90 deg, 3 o'clock: [2] (chair) is directly to the right.")


def test_correct_answer_earns_everything(row):
    assert gr.score_answer(row, row["answer"]) == pytest.approx(
        {"total": 2.2, "format": 0.2, "task": 2.0, "octant": 1.0, "bearing": 1.0, "consistency": 1.0, "coords": 1.0})


def test_parse_reads_every_step(row):
    p = gr.parse_steps(row["answer"])
    assert (p["ids"], p["facing"], p["target"], p["bearing"], p["clock"], p["final_id"], p["octant"]) == ((0, 1, 2), 0, -90, 90, 3, 2, "directly to the right")
    assert p["xy"] == [(0.0, 0.0), (0.5, 0.0), (0.0, -0.5)] and p["target_vec"] == (0.0, -0.5)


@pytest.mark.parametrize("spread", [1.0, 0.1, 0.02])
def test_every_generated_reference_earns_the_full_reward(spread):
    """Includes objects almost on top of each other, where rounding moves the written headings a lot."""
    rng = random.Random(0)
    for _ in range(5000):
        xyz = [[rng.uniform(-spread, spread) for _ in range(3)] for _ in range(3)]
        r = make_row(xyz)
        s = gr.score_answer(r, r["answer"])
        assert s["task"] == pytest.approx(2.0), (r["answer"], s)


def test_real_v3_5_model_answers_are_all_readable():
    """The 50 locked-split answers v3.5 actually wrote. Scored only, never trained on."""
    saved = json.loads((ROOT / "results" / "v3_5_eval_results.json").read_text())["per_question"]
    qs = [q for split in saved.values() for q in split if q["task"] == "perspective"]
    assert len(qs) == 50
    consistent = 0
    for q in qs:
        p = gr.parse_steps(q["v3_5"])
        assert p is not None, q["v3_5"]
        gt = q["gt"]
        meta = dict(zip(("obs", "face", "tgt"), p["ids"]), octant=next(o for o in sorted(OCTANTS, key=len, reverse=True) if o in gt),
                    bearing_deg=float(gt.split("bearing ")[1].split(" ")[0]))
        parts = gr.score_steps(meta, q["v3_5"])
        assert (parts["octant"] == 1.0) == score_prediction({"task": "perspective", "question": "", "meta": meta}, q["v3_5"])["correct"]
        consistent += parts["consistency"] == 1.0
    assert 0 < consistent < 50  # the reward separates real answers: it is neither always on nor always off


# ---------------------------------------------------------------- truncated and malformed answers

def test_every_possible_truncation_scores_zero(row):
    for n in range(len(row["answer"])):
        assert gr.score_answer(row, row["answer"][:n])["total"] == 0.0


def test_answer_that_hit_the_cap_scores_zero(row):
    assert gr.score_answer(row, row["answer"], finished=False)["total"] == 0.0


@pytest.mark.parametrize("change", [
    lambda s: s + " Or directly behind.",
    lambda s: "Sure! " + s,
    lambda s: s.replace("Facing (0.50, 0.00) heading 0 deg. ", ""),
    lambda s: s.replace("Bearing 90 deg, 3 o'clock", "Bearing 90 deg"),
    lambda s: s.replace("directly to the right", "over there"),
    lambda s: s.replace("(0.50, 0.00)", "(0.5, 0)"),
    lambda s: s.replace("Bearing 90", "Bearing 450"),
    lambda s: s.replace("Bearing 90", "Bearing 270"),
    lambda s: s.replace("3 o'clock", "15 o'clock"),
    lambda s: s.replace("3 o'clock", "0 o'clock"),
    lambda s: s.replace("[2] at", "[3] at"),
    lambda s: s.replace(": [2] (", ": [1] ("),
    lambda s: s.replace("[0] at", "[9] at").replace("[1] at", "[0] at").replace("[9] at", "[1] at"),
    lambda s: s + "\n" + s,
    lambda s: "",
])
def test_broken_format_or_wrong_ids_score_zero(row, change):
    bad = change(row["answer"])
    assert bad != row["answer"]
    assert gr.score_answer(row, bad)["total"] == 0.0


def test_skipping_the_working_scores_zero(row):
    assert gr.score_answer(row, "[2] (chair) is directly to the right (3 o'clock, bearing +90.0 deg).")["total"] == 0.0


# ---------------------------------------------------------------- answers whose steps do not follow from each other

@pytest.mark.parametrize("old,new,step", [
    ("Facing (0.50, 0.00)", "Facing (0.90, 0.40)", "facing_offset"),
    ("Target (0.00, -0.50)", "Target (0.30, -0.50)", "target_offset"),
    ("heading 0 deg", "heading 60 deg", "facing_heading"),
    ("heading -90 deg", "heading 10 deg", "target_heading"),
    ("Bearing 90 deg, 3 o'clock", "Bearing 30 deg, 1 o'clock", "subtraction"),
    ("3 o'clock", "7 o'clock", "clock"),
    ("directly to the right", "front-right", "octant"),
])
def test_each_broken_step_is_caught(row, old, new, step):
    text = row["answer"].replace(old, new)
    assert text != row["answer"]
    assert gr.step_checks(gr.parse_steps(text))[step] == 0.0
    s = gr.score_answer(row, text)
    assert s["consistency"] == 0.0 and s["format"] == gr.FORMAT_REWARD
    assert s["total"] < gr.score_answer(row, row["answer"])["total"]


def test_lucky_final_word_scores_below_real_working(row):
    lucky = row["answer"].replace("heading -90 deg. Bearing 90 deg, 3 o'clock", "heading 10 deg. Bearing 170 deg, 6 o'clock")
    s = gr.score_answer(row, lucky)
    assert (s["octant"], s["bearing"], s["consistency"]) == (1.0, 0.0, 0.0)
    assert s["total"] == pytest.approx(1.2)


def test_small_slips_cost_less_than_large_ones(row):
    v = [gr.score_answer(row, row["answer"].replace("heading -90", f"heading {-90 + e}").replace("Bearing 90", f"Bearing {90 - e}"))["consistency"] for e in (0, 5, 12, 40)]
    assert v[0] == 1.0 and v[0] > v[1] > v[2] > v[3] == 0.0


def test_invented_coordinates_earn_no_consistency(row):
    fake = make_row(at_bearing(0), true_xy=False)["answer"]  # flawless maths about a made-up room
    assert min(gr.step_checks(gr.parse_steps(fake)).values()) == 1.0
    s = gr.score_answer(row, fake)
    assert (s["coords"], s["consistency"], s["octant"]) == (0.0, 0.0, 0.0)
    assert gr.score_answer({k: v for k, v in row.items() if k != "true_xy"}, fake)["consistency"] == 1.0  # why the trainer adds true_xy


def test_slightly_wrong_coordinates_are_scaled(row):
    near = make_row([RIGHT[0], RIGHT[1], [0.0, -0.62, 0.0]], true_xy=False)["answer"]
    s = gr.score_answer(row, near)
    assert s["coords"] == pytest.approx(0.7) and s["consistency"] == pytest.approx(0.7) and s["octant"] == 1.0


# ---------------------------------------------------------------- angles that wrap around

def test_angle_gap_wraps():
    assert [gr.angle_gap(*x) for x in ((179, -179), (-180, 180), (0, 360), (90, -90), (-170, 165))] == [2, 0, 0, 180, 25]


@pytest.mark.parametrize("deg", [180, 179.6, -179.6, 179, -179, 158, -158])
def test_directly_behind_from_both_sides(deg):
    r = make_row(at_bearing(deg))
    assert r["meta"]["octant"] == "directly behind"
    assert gr.score_answer(r, r["answer"])["task"] == pytest.approx(2.0)


@pytest.mark.parametrize("said", [180, -180])
def test_plus_and_minus_180_are_the_same_bearing(said):
    r = make_row(at_bearing(180))
    assert "Bearing 180 deg" in r["answer"]
    assert gr.score_answer(r, r["answer"].replace("Bearing 180", f"Bearing {said}"))["task"] == pytest.approx(2.0)


def test_bearing_error_across_the_wrap_is_small():
    r = make_row(at_bearing(179))
    other_side = make_row(at_bearing(-179), true_xy=False)["answer"]
    assert "Bearing 179" in r["answer"] and "Bearing -179" in other_side
    s = gr.score_answer(r, other_side)
    assert s["octant"] == 1.0 and s["bearing"] == pytest.approx(1 - 1 / 45) and s["consistency"] == 1.0


def test_heading_subtraction_wraps():
    # Facing 170 deg, target -170 deg: 170 - (-170) = 340, which is a bearing of -20 deg.
    p = lambda d: [math.cos(math.radians(d)), math.sin(math.radians(d)), 0.0]
    r = make_row([[0.0, 0.0, 0.0], p(170), p(-170)])
    assert "heading 170 deg" in r["answer"] and "heading -170 deg" in r["answer"] and "Bearing -20 deg" in r["answer"]
    assert gr.score_answer(r, r["answer"])["task"] == pytest.approx(2.0)
    assert gr.step_checks(gr.parse_steps(r["answer"].replace("Bearing -20", "Bearing 20")))["subtraction"] == 0.0


def test_octant_and_clock_match_the_dataset_rule():
    for i in range(-1800, 1801):
        ang = i / 10 + 0.03  # off the exact boundaries, where floating point decides
        rel = compute_octant_relation_zup(*at_bearing(ang))
        assert gr.bearing_octant(ang) == rel["octant"], ang
        assert f"{gr.bearing_clock(ang)} o'clock" == rel["clock_direction"], ang
    assert [gr.bearing_octant(b) for b in (22.5, 67.5, 112.5, 157.5, -22.5, -67.5, -112.5, -157.5)] == [
        "directly in front", "front-right", "directly to the right", "back-right", "directly in front", "front-left", "directly to the left", "back-left"]


def test_only_boundary_bearings_allow_two_octants():
    allowed = lambda b: {o for o in OCTANTS if gr.step_checks({**gr.parse_steps(make_row(at_bearing(b))["answer"]), "octant": o})["octant"] == 1.0}
    assert allowed(45) == {"front-right"} and allowed(21) == {"directly in front"} and allowed(24) == {"front-right"}
    assert allowed(22) == allowed(23) == {"directly in front", "front-right"}


def test_neighbouring_octant_wraps(row):
    r = make_row(at_bearing(-20))  # "directly in front"; its neighbours are front-left (index 7) and front-right (index 1)
    say = lambda o: gr.score_answer(r, r["answer"].replace("directly in front", o))["octant"]
    assert [say(o) for o in ("directly in front", "front-left", "front-right", "back-left")] == [1.0, 0.5, 0.5, 0.0]


# ---------------------------------------------------------------- the other rewards are unchanged

def test_other_tasks_keep_their_v3_3b_rewards():
    dist = {"task": "distance", "question": "", "answer": "", "meta": {"i": 2, "j": 0, "distance": 0.90}}
    say = "Distance from [2] (chair) to [0] (bed) is {} units."
    assert gr.score_answer(dist, say.format("0.90")) == pytest.approx({"total": 1.7, "format": 0.2, "task": 1.5})
    assert gr.score_answer(dist, say.format("1.10"))["task"] == pytest.approx(0.15 / 0.35)
    near = {"task": "nearest", "question": "Which is closer to [4]: [1] or [7]?", "meta": {"query_id": 4, "target_id": 7}}
    assert [gr.score_answer(near, f"[{i}] (desk) is closer to [4] at 0.30 units (vs 0.90).")["total"] for i in (7, 1, 2)] == [1.2, 0.2, 0.0]
    closest = {"task": "nearest", "question": "What is the closest object to [4]?", "meta": {"query_id": 4, "target_id": 7}}
    assert gr.score_answer(closest, "The closest object to [4] (bed) is [7] (desk) at 0.30 units.")["task"] == 1.0
    find = {"task": "grounding", "question": "Which object ID corresponds to the chair?", "meta": {"obj_id": 1, "label": "chair"}}
    assert [gr.score_answer(find, f"The chair is [{i}] at (0.10, -0.20, 0.00).")["task"] for i in (1, 2)] == [1.0, 0.0]
    name = {"task": "grounding", "question": "What is object [1]?", "meta": {"obj_id": 1, "label": "chair"}}
    assert [gr.score_answer(name, f"[1] is a {x} at (0.10, -0.20, 0.00).")["task"] for x in ("chair", "bed")] == [1.0, 0.0]


def test_old_direction_format_still_scores_for_old_checkpoints():
    old = {"task": "perspective", "question": "", "answer": "[3] (lamp) is front-left (10 o'clock, bearing -45.0 deg).", "meta": {"tgt": 3, "octant": "front-left"}}
    got = [gr.score_answer(old, f"[3] (lamp) is {o} (12 o'clock, bearing +1.0 deg).") for o in ("front-left", "directly in front", "front-right")]
    assert [s["task"] for s in got] == [1.0, 0.5, 0.0] and set(got[0]) == {"total", "format", "task"}


def test_group_advantage_prefers_real_working(row):
    good, lucky = row["answer"], row["answer"].replace("heading -90", "heading 10")
    wrong = row["answer"].replace("directly to the right", "directly behind")
    adv = gr.group_advantages([gr.score_answer(row, x)["total"] for x in (good, lucky, wrong, good[:50])])
    assert adv == sorted(adv, reverse=True) and len(set(adv)) == 4 and sum(adv) == pytest.approx(0)


# ---------------------------------------------------------------- the trainer, on a tiny model

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A v3.6-shaped checkpoint and dataset: fp32 projector, coord_head.pt, LoRA adapter, 'steps' answers."""
    for lib in ("torch", "transformers", "peft"):
        pytest.importorskip(lib)
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    import native_3dgs_llm as core
    import run_grpo_v3_3b as base

    d, root, d_llm = torch.device("cpu"), tmp_path_factory.mktemp("tiny"), 32
    torch.manual_seed(0)
    chars = [chr(i) for i in range(32, 127)] + ["\n"]
    special = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>", *core.SPECIAL_3D_TOKENS]
    tk = Tokenizer(models.WordLevel({c: i for i, c in enumerate(special + chars)}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    tk.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", additional_special_tokens=special[2:])

    def base_model():
        torch.manual_seed(1)
        m = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=d_llm, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
                                         num_key_value_heads=1, head_dim=16, max_position_embeddings=1024, tie_word_embeddings=True))
        m.enable_input_require_grads()
        return m

    asked_for = []

    def fake_setup(model_id="none", stage=1, adapter_dir=None, **_):
        asked_for.append(model_id)
        return PeftModel.from_pretrained(base_model(), adapter_dir, is_trainable=stage == 2), tok, tok.convert_tokens_to_ids(core.OBJ_SEM_TOKEN), tok.convert_tokens_to_ids(core.OBJ_POS_TOKEN)

    ckpt, data = root / "v3_6" / "stage2_final", root / "data"
    data.mkdir()
    lora = get_peft_model(base_model(), LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]))
    cfg = {"version": "v3.6", "projector_dtype": "fp32", "lambda_coord": 10.0, "coord_head": "bounded", "coord_gain": 1.0, "projector_type": "disentangled_2tok",
           "d_sem_in": core.SEM_INPUT_DIM, "use_2d_crop_fusion": False, "d_pos_in": core.POS_INPUT_DIM, "d_hidden": d_llm, "d_llm": d_llm, "stage": 2,
           "model_id": "Qwen/Qwen3-tiny", "loss_log": [{"step": 1, "loss": 1.0}]}
    core.save_v3_checkpoint(ckpt, core.DisentangledProjector3D(core.SEM_INPUT_DIM, core.POS_INPUT_DIM, d_llm, d_llm), lora, cfg)
    torch.save(core.CoordinateRecoveryHead(d_llm, "bounded", 1.0).state_dict(), ckpt / "coord_head.pt")

    rng, scenes, rows, labels = random.Random(0), {}, [], ["bed", "chair", "desk", "lamp"]
    for s in range(3):
        geom = torch.tensor([[rng.uniform(-0.8, 0.8) for _ in range(3)] + [0.2, 0.2, 0.2] for _ in labels])
        scenes[f"train_{s}"] = {"geom_6d": geom, "labels": labels, "uni3d": torch.randn(4, core.UNI3D_FEAT_DIM), "color_6d": torch.rand(4, 6)}
        for n in range(4):
            perm, yaw = rng.sample(range(4), 4), rng.choice([0.0, 90.0, 37.0])
            g = core.rotate_geom_6d_z_yaw(geom[perm].numpy(), yaw)
            lb, xyz = [labels[k] for k in perm], g[:, :3].tolist()
            dist = lambda i, j: math.dist(xyz[i], xyz[j])
            near = min((1, 2, 3), key=lambda j: dist(0, j))
            head = {"scene_id": f"train_{s}", "perm": perm, "yaw_deg": yaw}
            r = make_row(xyz, (0, 1, 2), true_xy=False, label=lb[2])
            rows += [{**head, **r},
                     {**head, "task": "distance", "question": "What is the 3D Euclidean distance between [0] and [1]?", "meta": {"i": 0, "j": 1, "distance": round(dist(0, 1), 4)},
                      "answer": f"Distance from [0] ({lb[0]}) to [1] ({lb[1]}) is {dist(0, 1):.2f} units."},
                     {**head, "task": "nearest", "question": "What is the closest object to [0]?", "meta": {"query_id": 0, "target_id": near},
                      "answer": f"The closest object to [0] ({lb[0]}) is [{near}] ({lb[near]}) at {dist(0, near):.2f} units."},
                     {**head, "task": "grounding", "question": f"Which object ID corresponds to the {lb[3]}?", "meta": {"obj_id": 3, "label": lb[3]},
                      "answer": f"The {lb[3]} is [3] at (0.10, 0.20, -0.30)."}]
    torch.save(scenes, data / "scene_features.pt")
    (data / "stage2_train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    mp = pytest.MonkeyPatch()
    mp.setattr(base, "setup_qwen3_4b", fake_setup)
    yield {"root": root, "ckpt": ckpt, "data": data, "tok": tok, "rows": rows, "cfg": cfg, "asked_for": asked_for}
    mp.undo()


def args_for(tiny, out, *extra):
    return ["--init_ckpt", str(tiny["ckpt"]), "--dataset_dir", str(tiny["data"]), "--out_dir", str(out / "stage3_grpo"), "--device", "cpu", "--steps", "4", "--prompts", "4",
            "--G", "3", "--micro", "4", "--dev_per_task", "1", "--eval_every", "2", "--save_every", "2",
            "--max_new", "100", "--max_new_direction", "300", *extra]  # the toy tokenizer uses one token per character


@pytest.fixture
def scripted(tiny, monkeypatch):
    """Replace generation by correct answers, broken ones and cut-off ones, picked with torch's random state like real sampling."""
    import torch
    import run_grpo_v3_7 as g
    tok = tiny["tok"]

    def sample(self, rows, max_new, greedy=False):
        out = []
        for r in rows:
            pick = 0 if greedy else int(torch.randint(0, 3, (1,)))
            text = [r["answer"], r["answer"].replace("0.", "1.", 1), r["answer"][:20]][pick]
            ids = tok(text, add_special_tokens=False).input_ids + ([tok.convert_tokens_to_ids("<|im_end|>")] if pick < 2 else [])
            assert len(ids) <= max_new
            out.append((ids, text, pick < 2))
        return out

    monkeypatch.setattr(g.Policy, "sample", sample)
    return g


def weights(out):
    import torch
    from safetensors.torch import load_file
    p = Path(out) / "stage3_grpo"
    return {**{f"proj.{k}": v for k, v in torch.load(p / "projector.pt", weights_only=True).items()},
            **{f"head.{k}": v for k, v in torch.load(p / "coord_head.pt", weights_only=True).items()},
            **{f"lora.{k}": v for k, v in load_file(p / "lora_adapter" / "adapter_model.safetensors").items()}}


@pytest.fixture
def full_run(tiny, scripted, tmp_path):
    scripted.main(args_for(tiny, tmp_path / "full"))
    return tmp_path / "full"


def test_run_trains_and_saves_in_v3_6_format(tiny, scripted, full_run):
    import torch
    from native_3dgs_llm import CoordinateRecoveryHead, load_v3_projector
    out = full_run / "stage3_grpo"
    assert tiny["asked_for"][-1] == "Qwen/Qwen3-tiny"  # the base model comes from the checkpoint, not from a default
    proj, cfg = load_v3_projector(out, device="cpu")  # no dtype given: the evaluator's path
    assert {p.dtype for p in proj.parameters()} == {torch.float32}
    assert (cfg["projector_dtype"], cfg["version"], cfg["init_version"], cfg["model_id"], cfg["lambda_coord"]) == ("fp32", "v3.7", "v3.6", "Qwen/Qwen3-tiny", 10.0)
    assert set(tiny["cfg"]) - {"loss_log"} <= set(cfg)
    head = CoordinateRecoveryHead(cfg["d_llm"], cfg["coord_head"], cfg["coord_gain"])
    head.load_state_dict(torch.load(out / "coord_head.pt", weights_only=True))
    before, after = load_v3_projector(tiny["ckpt"], device="cpu")[0].state_dict(), proj.state_dict()
    assert all(any(not torch.equal(before[k], after[k]) for k in before if k.startswith(b)) for b in ("sem_proj", "pos_proj"))
    assert not torch.equal(head.out.weight, torch.load(tiny["ckpt"] / "coord_head.pt", weights_only=True)["out.weight"])
    lora = [v for k, v in weights(full_run).items() if "lora_B" in k]
    assert lora and any(v.abs().sum() > 0 for v in lora)  # LoRA B starts at zero
    assert [x["step"] for x in cfg["dev_log"]] == [0, 2, 4] and len(cfg["grpo_log"]) == 4
    assert cfg["dev_log"][0]["dir_consistency"] == 1.0 and cfg["dev_log"][0]["perspective"] == pytest.approx(2.0)
    assert any(x["coord_mse"] for x in cfg["grpo_log"]) and any(x["cut_off"] > 0 for x in cfg["grpo_log"])


def test_resume_gives_exactly_the_same_weights(tiny, scripted, full_run, tmp_path, monkeypatch):
    """Kill the run right after its step-2 save, lose the machine, continue from the mirror: bit-identical result."""
    import torch
    mirror, real_save = tmp_path / "drive" / "resume_stage3_grpo.pt", scripted.save_resume

    def save_then_die(*x):
        real_save(*x)
        raise KeyboardInterrupt

    monkeypatch.setattr(scripted, "save_resume", save_then_die)
    with pytest.raises(KeyboardInterrupt):
        scripted.main(args_for(tiny, tmp_path / "lost", "--resume_mirror", str(mirror)))
    assert (tmp_path / "lost" / "resume_stage3_grpo.pt").read_bytes() == mirror.read_bytes()
    assert not list(tmp_path.rglob("*.tmp")) and not (tmp_path / "lost" / "stage3_grpo").exists()
    monkeypatch.setattr(scripted, "save_resume", real_save)
    scripted.main(args_for(tiny, tmp_path / "new", "--resume_from", str(mirror)))
    a, b = weights(full_run), weights(tmp_path / "new")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    log = lambda p: json.loads((p / "stage3_grpo" / "config.json").read_text())
    assert log(full_run)["grpo_log"] == log(tmp_path / "new")["grpo_log"] and log(full_run)["dev_log"] == log(tmp_path / "new")["dev_log"]
    with pytest.raises(AssertionError, match="Settings differ.*lora_lr"):
        scripted.main(args_for(tiny, tmp_path / "x", "--resume_from", str(mirror), "--lora_lr", "1e-3"))


def test_step_without_any_update_logs_no_coord_error(tiny, scripted, tmp_path, monkeypatch, capsys):
    """If every answer in a group scores the same there is nothing to learn, so 0.0 would wrongly read as a perfect fit."""
    sample = scripted.Policy.sample
    monkeypatch.setattr(scripted.Policy, "sample", lambda self, rows, max_new, greedy=False: sample(self, rows, max_new, greedy=True))
    scripted.main(args_for(tiny, tmp_path))
    log = json.loads((tmp_path / "stage3_grpo" / "config.json").read_text())["grpo_log"]
    assert [(x["active"], x["coord_mse"]) for x in log] == [(0, None)] * 4
    assert "coord_mse=n/a" in capsys.readouterr().out
    assert [scripted.window_mean([{"m": v} for v in vs], "m") for vs in ((None, 0.2, 0.4), (None,))] == ["0.300", "n/a"]


def test_sweeps_in_one_folder_keep_separate_resume_files(tiny, scripted, tmp_path):
    for name in ("lr_a", "lr_b"):
        scripted.main(args_for(tiny, tmp_path, "--out_dir", str(tmp_path / name)))
    assert sorted(p.name for p in tmp_path.glob("resume_*")) == ["resume_lr_a.pt", "resume_lr_b.pt"]


def test_sampling_after_training_is_back_in_eval_mode(tiny):
    import torch
    import run_grpo_v3_7 as g
    pol = g.Policy(str(tiny["ckpt"]), str(tiny["data"]), "cpu")
    row = tiny["rows"][:1]
    first = pol.sample(row, 8, greedy=True)
    pol.train_mode()
    assert pol.llm.training and pol.llm.is_gradient_checkpointing and not pol.llm.config.use_cache
    pol.answer_logp(row, [first[0][0]]).sum().backward()
    again = pol.sample(row, 8, greedy=True)
    assert not any(m.training for m in pol.llm.modules()) and not pol.llm.is_gradient_checkpointing and pol.llm.config.use_cache
    assert again == first
    assert all(m.p == 0.0 for m in pol.llm.modules() if isinstance(m, torch.nn.Dropout))


def test_failed_save_keeps_the_previous_file(tiny, tmp_path, monkeypatch):
    import torch
    import run_grpo_v3_7 as g
    path, mirror = str(tmp_path / "a" / "r.pt"), str(tmp_path / "b" / "r.pt")
    g.save_resume(path, mirror, {"step": 1})

    def torn_write(_, target):
        Path(target).write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(g.torch, "save", torn_write)
    with pytest.raises(OSError):
        g.save_resume(path, mirror, {"step": 2})
    monkeypatch.undo()
    assert [torch.load(p, weights_only=False)["step"] for p in (path, mirror)] == [1, 1]


def test_generation_caps(tiny):
    """Defaults are 180 / 56, and real generation on a mixed batch respects them and keeps the order."""
    import torch
    import run_grpo_v3_7 as g
    a = g.parse_args([])
    assert (a.max_new_direction, a.max_new) == (180, 56)
    torch.manual_seed(0)
    pol = g.Policy(str(tiny["ckpt"]), str(tiny["data"]), "cpu")
    pol.eos = -1; pol.llm.generation_config.eos_token_id = None  # never stop early, so every answer runs to its cap
    batch = tiny["rows"][:4] + tiny["rows"][4:6]
    smp = g.sample_capped(pol, batch, a)
    assert [r["task"] for r in batch] == ["perspective", "distance", "nearest", "grounding", "perspective", "distance"]
    assert [len(s[0]) for s in smp] == [180, 56, 56, 56, 180, 56] and not any(s[2] for s in smp)


def test_longest_worked_answer_fits_the_direction_cap(tiny):
    """Real Qwen3 token counts are checked at start-up by check_references; here only that the check works."""
    import run_grpo_v3_7 as g
    ok = g.parse_args(args_for(tiny, tiny["root"]))
    assert g.check_references(tiny["rows"], tiny["tok"], ok)["perspective"] > 180  # one token per character
    with pytest.raises(ValueError, match="perspective answer needs"):
        g.check_references(tiny["rows"], tiny["tok"], g.parse_args(["--max_new", "100"]))


def test_wrong_dataset_is_refused(tiny):
    import run_grpo_v3_7 as g
    old = {**tiny["rows"][0], "answer": "[2] (chair) is directly behind (6 o'clock, bearing +180.0 deg)."}
    with pytest.raises(ValueError, match="steps"):
        g.check_references([old], tiny["tok"], g.parse_args([]))


def test_coord_head_loading(tiny, tmp_path):
    import run_grpo_v3_7 as g
    lam, head = g.load_coord_head(tiny["ckpt"], tiny["cfg"], -1.0, "cpu")
    assert (lam, head.kind, head.gain) == (10.0, "bounded", 1.0)
    assert g.load_coord_head(tiny["ckpt"], tiny["cfg"], 0.0, "cpu") == (0.0, None)
    assert g.load_coord_head(tmp_path, {"d_llm": 32}, -1.0, "cpu") == (0.0, None)  # older checkpoints never had one
    with pytest.raises(FileNotFoundError, match="coord_head.pt"):
        g.load_coord_head(tmp_path, tiny["cfg"], -1.0, "cpu")


def test_coord_loss_reaches_only_the_position_branch(tiny):
    import run_grpo_v3_7 as g
    pol = g.Policy(str(tiny["ckpt"]), str(tiny["data"]), "cpu")
    _, head = g.load_coord_head(tiny["ckpt"], pol.cfg, -1.0, "cpu")
    g.coord_loss(pol, head, tiny["rows"][:4]).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in pol.proj.pos_proj.parameters())
    assert all(p.grad is None for p in [*pol.proj.sem_proj.parameters(), *pol.lora])


def test_true_xy_matches_the_answers_in_the_dataset(tiny):
    """The trainer's geometry must be the shuffled, rotated scene the answers were written from."""
    import torch
    import run_grpo_v3_7 as g
    scenes = torch.load(tiny["data"] / "scene_features.pt", weights_only=False)
    for r in (r for r in tiny["rows"] if r["task"] == "perspective"):
        s = gr.score_answer({**r, "true_xy": g.true_geometry(scenes, r)[:, :2].tolist()}, r["answer"])
        assert s["coords"] == 1.0 and s["task"] == pytest.approx(2.0)
