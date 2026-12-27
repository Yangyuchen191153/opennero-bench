"""Default scene used by OpenNero simulation and replay runs."""
from pathlib import Path


def default_scene():
    return Path(__file__).resolve().parents[1] / "scenes" / "opennero_head_visual_preview.usda"
