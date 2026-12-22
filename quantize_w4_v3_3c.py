"""quantize_w4_v3_3c.py - Compress a merged checkpoint to 4-bit weights (group size 128, no calibration data) for vLLM. Run in its own environment."""
import argparse
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True); a = ap.parse_args()
m = AutoModelForCausalLM.from_pretrained(a.src, dtype="auto"); tok = AutoTokenizer.from_pretrained(a.src)
oneshot(model=m, recipe=QuantizationModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]))
m.save_pretrained(a.dst, save_compressed=True); tok.save_pretrained(a.dst); print("QUANT_DONE")
