from typing import Any

import torch
from peft.tuners.tuners_utils import BaseTuner, BaseTunerLayer
from torch import nn

from .config import GOATConfig
from .layer import LinearLoST
from .pattern import Pattern
from peft import LoraModel
import re

class GOATModel(LoraModel):
    prefix: str = "lost_"

    def _create_and_replace(
        self, goat_config: GOATConfig, adapter_name: str,
        target: nn.Module, target_name: str, parent: nn.Module, **kwargs: Any,
    ) -> None:
        # 1. 反向拼接目标模块的完整路径（关键：通过 parent 和 target_name 找完整路径）
        full_module_path = self._get_full_module_path(target_name, target)
        # print(target_name, "->", full_module_path)
        # 2. 从完整路径中提取层数（和之前逻辑一致）
        layer_num = self._extract_layer_num(full_module_path)
        # print(layer_num)

        pattern = Pattern.for_layer(target.in_features, goat_config.block_size, goat_config.num_groups,
                                    goat_config.depth, layer_num)
        new_module = self._create_new_module(adapter_name, target, pattern)
        self._replace_module(parent, target_name, new_module, target)

    def _get_full_module_path(self, target_name: str, target: nn.Module) -> str:
        """
        核心辅助函数：通过父模块 + 目标模块名，反向找到目标模块的完整路径
        原理：遍历整个模型的 named_modules，匹配到目标模块实例，返回其完整路径
        """
        # 遍历模型所有模块，找目标模块（parent 的 target_name 属性对应的实例）
        for full_path, module in self.model.named_modules():
            # 验证：模块实例一致 + 路径的最后一段是 target_name
            if module is target and full_path.endswith(target_name):
                return full_path
        # 若未匹配到（极端情况），返回默认路径
        return f"unknown.parent.{target_name}"

    def _extract_layer_num(self, module_path: str) -> int:
        """从完整模块路径中提取层数（和之前逻辑一致）"""
        match = re.search(r"\.layers\.(\d+)\.", module_path)
        if match:
            return int(match.group(1))
        return 0  # 未匹配到返回默认值 0

    @staticmethod
    def _create_new_module(adapter_name: str, target: nn.Module, pattern: Pattern) -> nn.Module:
        if isinstance(target, BaseTunerLayer):
            target_base_layer = target.get_base_layer()
        else:
            target_base_layer = target

        if isinstance(target_base_layer, torch.nn.Linear):
            # if min(target.weight.shape[0],target.weight.shape[1]) < kwargs['lora_rank']:
            #     return target
            new_module = LinearLoST(base_layer=target, adapter_name=adapter_name, pattern=pattern)
        else:
            raise ValueError(
                f"The target module `{target}` is not supported. "
                f"Currently, only the following modules are supported: `torch.nn.Linear`.")

        return new_module

    def get_aux_loss(self, adapter_name="default") -> torch.Tensor:
        model_loss = torch.tensor(0, dtype=torch.float).to(self.model.device)
        for name, module in self.model.named_modules():
            if name.endswith('moe_layer'):
                layer_loss = module[adapter_name].layer_loss
                model_loss += layer_loss
        return model_loss

    def _set_adapter_layers(self, enabled=True):
        for module in self.model.modules():
            if isinstance(module, LinearLoST):
                module.enable_adapters(enabled)

    def set_adapter(self, adapter_name="default"):

        from peft.tuners.tuners_utils import BaseTunerLayer
        from peft.utils import ModulesToSaveWrapper
        
        if isinstance(adapter_name, list):
            adapter_name = adapter_name[0]
        
        _adapters_has_been_set = False
        for _, module in self.named_modules():
            if isinstance(module, (BaseTunerLayer, ModulesToSaveWrapper)):
                if hasattr(module, "set_adapter"):
                    module.set_adapter(adapter_name)
                else:
                    module.active_adapter = adapter_name
                _adapters_has_been_set = True

        if not _adapters_has_been_set:
            raise ValueError(
                "Did not succeeded in setting the adapter. Please make sure you are using a model that supports adapters."
            )

    def enable_adapter_layers(self):
        self._set_adapter_layers(enabled=True)

    def disable_adapter_layers(self):
        self._set_adapter_layers(enabled=False)