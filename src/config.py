import yaml, torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_config(path=None):
    cfg = yaml.safe_load(open(path or ROOT / "configs" / "default.yaml"))
    if cfg.get("device", "auto") == "auto":
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg
