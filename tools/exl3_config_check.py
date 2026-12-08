import json
import sys

sys.path.insert(0, "/content/exllamav3")
from exllamav3.model.config import Config

D = "/content/models/Qwen4-35B-A3B-EXL3-2.0bpw"
raw = json.load(open(D + "/config.json", encoding="utf-8"))
print("STATE raw_arch", raw.get("architectures"), "has_text_config", "text_config" in raw)
tc = raw.get("text_config", {})
for k in ("output_gate_type", "ple_layer_ids", "indexer_head_dim", "hc_count",
          "num_experts", "num_experts_per_tok"):
    print("STATE raw", k, tc.get(k, "MISSING"))

c = Config.from_directory(D)
print("STATE config_class", type(c).__name__, "arch", getattr(c, "arch_string", "MISSING"))
for k in ("output_gate_type", "ple_layer_ids", "indexer_head_dim", "hc_mult",
          "num_experts", "num_experts_per_tok"):
    print("STATE cfg", k, getattr(c, k, "MISSING"))
