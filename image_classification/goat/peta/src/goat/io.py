"""GOAT's custom tuner registration and adapter-only checkpoint path for PEFT 0.14."""

import os
from pathlib import Path
import tempfile

import torch
from peft import get_peft_model
from peft.mapping import PEFT_TYPE_TO_CONFIG_MAPPING
from peft.peft_model import PEFT_TYPE_TO_MODEL_MAPPING
from safetensors import safe_open
from safetensors.torch import save_file

from .config import GOATConfig
from .model import GOATModel


def register_lost_with_peft():
    PEFT_TYPE_TO_CONFIG_MAPPING["GOAT"] = GOATConfig
    PEFT_TYPE_TO_MODEL_MAPPING["GOAT"] = GOATModel


def create_adapter(model, block_size=64, groups=2):
    register_lost_with_peft()
    config = GOATConfig(
        depth=model.config.vision_config.num_hidden_layers, block_size=block_size, num_groups=groups,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        modules_to_save=["classifier"], bias="none",
    )
    return get_peft_model(model, config)


def _weights(model):
    return {key: tensor for key, tensor in model.state_dict().items()
            if key.endswith(".lost_values.default") or ".classifier.modules_to_save.default." in key}


def _layout(config):
    return f"{config.depth}/{config.block_size}/{config.num_groups}"


def save_adapter(model, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = model.peft_config["default"]
    state = {key: t.detach().cpu().contiguous() for key, t in _weights(model).items()}
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
        tmp = Path(f.name)
    try:
        save_file(state, str(tmp), metadata={"layout": _layout(config)})
        config.save_pretrained(directory)
        os.replace(tmp, directory / "adapter_model.safetensors")
    finally:
        tmp.unlink(missing_ok=True)


def load_adapter(base, directory, is_trainable=False):
    directory = Path(directory)
    register_lost_with_peft()
    config = GOATConfig.from_pretrained(directory)
    config.inference_mode = not is_trainable
    model = get_peft_model(base, config)
    expected = _weights(model)
    with safe_open(str(directory / "adapter_model.safetensors"), framework="pt", device="cpu") as data:
        if data.metadata().get("layout") != _layout(config) or set(data.keys()) != set(expected):
            raise ValueError("Checkpoint adapter keys or layer layout differ from the base model.")
        for key, target in expected.items():
            if list(target.shape) != data.get_slice(key).get_shape():
                raise ValueError(f"Unexpected checkpoint shape for {key}.")
        with torch.no_grad():
            for key, target in expected.items():
                target.copy_(data.get_tensor(key))
    if not is_trainable:
        model.requires_grad_(False)
        model.eval()
    return model
