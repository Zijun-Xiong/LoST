import torch
from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge
from torch import nn


class LinearLoST(nn.Module, BaseTunerLayer):
    adapter_layer_names = ("lost_values",)

    def __init__(self, base_layer, pattern, adapter_name):
        super().__init__()
        self.base_layer = base_layer
        self.pattern = pattern
        self.lost_values = nn.ParameterDict()
        self._disable_adapters = False
        self.merged_adapters = []
        self._active_adapter = adapter_name
        device = base_layer.weight.device
        dtype = torch.float64 if base_layer.weight.dtype == torch.float64 else torch.float32
        count = len(pattern.widths) * base_layer.out_features
        self.lost_values[adapter_name] = nn.Parameter(torch.zeros(count, device=device, dtype=dtype))

    def get_delta_weight(self, name="default"):
        base = self.base_layer
        values = self.lost_values[name]
        indices = self.pattern.coordinates(base.out_features, values.device)
        return values.new_zeros(base.weight.shape).index_put(indices, values)

    def forward(self, x):
        if self.disable_adapters and self.merged:
            self.unmerge()
        result = self.base_layer(x)
        if not self.disable_adapters and not self.merged:
            for name in self.active_adapters:
                if name in self.lost_values:
                    update = self.pattern.update(x, self.lost_values[name], self.base_layer.out_features)
                    result = result + update.to(result.dtype)
        return result

    @torch.no_grad()
    def merge(self, safe_merge=False, adapter_names=None):
        for name in check_adapters_to_merge(self, adapter_names):
            if name not in self.lost_values:
                continue
            weight = self.base_layer.weight
            indices = self.pattern.coordinates(weight.shape[0], weight.device)
            merged = weight[indices] + self.lost_values[name].to(weight.dtype)
            if safe_merge and not torch.isfinite(merged).all():
                raise ValueError("Nonfinite merged LoST weights.")
            weight[indices] = merged
            self.merged_adapters.append(name)

    @torch.no_grad()
    def unmerge(self):
        weight = self.base_layer.weight
        indices = self.pattern.coordinates(weight.shape[0], weight.device)
        while self.merged_adapters:
            name = self.merged_adapters.pop()
            weight[indices] -= self.lost_values[name].to(weight.dtype)
