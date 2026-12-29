import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    assert param.shape == loaded_weight.shape, (
        f"Shape mismatch: param {tuple(param.shape)} vs checkpoint {tuple(loaded_weight.shape)}"
    )
    param.data.copy_(loaded_weight)


def _rewrite_weight_name(weight_name: str, prefix_mapping: dict[str, str]) -> str:
    for src_prefix, dst_prefix in prefix_mapping.items():
        if weight_name.startswith(src_prefix):
            return dst_prefix + weight_name[len(src_prefix):]
    return weight_name


def load_model(model: nn.Module, path: str, strict: bool = True) -> dict[str, int]:
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    prefix_mapping = getattr(model, "weight_prefix_mapping", {})
    ignored_prefixes = tuple(getattr(model, "ignored_weight_prefixes", ()))

    safetensor_files = sorted(glob(os.path.join(path, "*.safetensors")))
    assert safetensor_files, f"No .safetensors files found in {path}"

    loaded_data_ptrs: set[int] = set()
    loaded_tensors = 0
    skipped_tensors = 0

    for file in safetensor_files:
        with safe_open(file, "pt", "cpu") as f:
            for raw_weight_name in f.keys():
                if ignored_prefixes and raw_weight_name.startswith(ignored_prefixes):
                    skipped_tensors += 1
                    continue

                weight_name = _rewrite_weight_name(raw_weight_name, prefix_mapping)
                for k, (v, shard_id) in packed_modules_mapping.items():
                    if k in weight_name:
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(raw_weight_name), shard_id)
                        loaded_data_ptrs.add(param.data_ptr())
                        loaded_tensors += 1
                        break
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(raw_weight_name))
                    loaded_data_ptrs.add(param.data_ptr())
                    loaded_tensors += 1

    if strict:
        missing = [
            name
            for name, param in model.named_parameters()
            if param.data_ptr() not in loaded_data_ptrs
        ]
        if missing:
            raise RuntimeError(f"Missing model parameters after loading {path}: {missing[:10]} (total {len(missing)})")

    return {"loaded_tensors": loaded_tensors, "skipped_tensors": skipped_tensors}
