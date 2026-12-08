"""Input-axis RSP/PSM for the GOAT vision tuner."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Pattern:
    din: int
    block_size: int
    offset: int

    @classmethod
    def for_layer(cls, din, block_size, groups, depth, layer):
        if not 1 <= groups <= block_size or not 0 <= layer < depth:
            raise ValueError("Invalid LoST block, group count or encoder layer index.")
        if din < block_size or din % block_size:
            raise ValueError(f"Input width {din} must be a positive multiple of {block_size}.")
        tau = (depth + groups - 1) // groups
        return cls(din, block_size, (layer // tau) * (block_size // groups))

    @property
    def widths(self):
        blocks = self.din // self.block_size
        if not self.offset:
            return (self.block_size,) * blocks
        return (self.offset,) + (self.block_size,) * (blocks - 1) + (self.block_size - self.offset,)

    def coordinates(self, dout, device):
        rows = torch.arange(dout, device=device)
        start, columns = 0, []
        for width in self.widths:
            columns.append(start + rows % width)
            start += width
        return rows.repeat(len(columns)), torch.cat(columns)

    def update(self, inputs, values, dout):
        """Segment-major values, one scalar per output row in every input segment."""
        b, s = self.block_size, self.offset
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            dtype = torch.promote_types(inputs.dtype, torch.float32)
            x = inputs.reshape(-1, self.din).to(dtype)
            weights = values.reshape(-1, dout).to(dtype)
            count = self.din // b - int(s > 0)
            if count:
                columns = x[:, s:s + count * b].reshape(x.shape[0], count, b).permute(2, 0, 1)
                start = int(s > 0)
                middle = weights[start:start + count]
                if dout % b:
                    middle = F.pad(middle, (0, b - dout % b))
                middle = middle.reshape(count, -1, b).permute(2, 0, 1)
                product = torch.bmm(columns, middle).permute(1, 2, 0)
                update = product.flatten(1)[:, :dout]
            if s:
                rows = torch.arange(dout, device=x.device)
                last = b - s
                left = x.index_select(1, rows % s) * weights[0]
                right = x.index_select(1, self.din - last + rows % last) * weights[-1]
                update = update + left + right if count else left + right
        return update.reshape(*inputs.shape[:-1], dout)
