"""Strict checkpoint loading; preserve legacy parameter names without silent skips."""

from collections.abc import Mapping
from pathlib import Path
import torch


def read_checkpoint(path):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Expected a state dictionary or checkpoint dictionary")
    return payload


def load_model_state(model, payload, model_name):
    state = payload.get("state_dict", payload.get("net", payload))
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint state_dict is not a mapping")
    renamed = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module."):]
        if model_name.startswith("imagenet_resnet"):
            if key.startswith("fc."):
                key = "linear." + key[3:]
            key = key.replace(".downsample.", ".shortcut.")
        if key in renamed:
            raise ValueError(f"Checkpoint key collision: {key}")
        renamed[key] = value
    # PyTorch's BatchNorm loader supplies num_batches_tracked for old checkpoints.
    model.load_state_dict(renamed, strict=True)


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
