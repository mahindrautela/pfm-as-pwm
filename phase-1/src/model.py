"""Condition the public LANL forward pass without changing its tokenizer or decoder."""
from contextlib import ExitStack
from copy import deepcopy
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from weights import native

METHODS = ("fields", "controlnet", "adaln", "additive")


def _depth_one_conv(layer, x):
    # One input plane and zero padding leave only the center kernel plane
    # nonzero. Slicing the Parameter preserves optimizer and checkpoint layout.
    if x.size(2) != 1:
        raise ValueError("Expected a single spatial depth plane")
    kernel = layer.weight[:, :, layer.kernel_size[0] // 2].contiguous()
    y = F.conv2d(x[:, :, 0], kernel, layer.bias, layer.stride[1:],
                 layer.padding[1:], layer.dilation[1:], layer.groups)
    return y.unsqueeze(2)


def use_depth_one_conv(model):
    layers = [m for m in model.base.patch_embedding.modules() if isinstance(m, nn.Conv3d)]
    if len(layers) != 2:
        raise ValueError("Unexpected LANL convolution stack")
    for layer in layers:
        if (layer.padding_mode != "zeros" or layer.kernel_size[0] != 2*layer.padding[0]+1
                or layer.dilation[0] != 1 or layer.stride[0] != 1):
            raise ValueError("Unsupported depth geometry")
        layer.forward = MethodType(_depth_one_conv, layer)
    return model


def zero_linear(width, out):
    layer = nn.Linear(width, out)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Conditioned(nn.Module):
    def __init__(self, base, channels, method, frozen):
        super().__init__()
        if method not in METHODS or channels not in (1, 2):
            raise ValueError((method, channels))
        self.base = base
        self.channels = channels
        self.method = method
        blocks = base.transformer_blocks
        width = base.patch_embedding.embed_dim
        # Exchangeable fields would otherwise lose coordinate and (u,v) identity.
        n_fields = channels + 3 * (method == "fields")
        self.slots = None
        if n_fields > 1:
            self.slots = nn.Parameter(torch.randn(n_fields, width) * 0.02)
        self.projections = nn.ModuleList()
        if method != "fields":
            self.encoder = nn.Sequential(nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, width))
        if method == "controlnet":
            self.copy_blocks = deepcopy(blocks)
            self.projections.extend(zero_linear(width, width) for _ in blocks)
        elif method == "adaln":
            self.projections.extend(zero_linear(width, 2 * width) for _ in range(2 * len(blocks)))
        elif method == "additive":
            self.projections.append(zero_linear(width, width))
        if frozen:
            # The native decoder is the task head, including its own LayerNorm.
            base.requires_grad_(False)
            base.decoder.requires_grad_(True)

    def counts(self):
        total = sum(p.numel() for p in self.parameters())
        return dict(total=total, trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
                    added=total - sum(p.numel() for p in self.base.parameters()))

    def volume(self, state, mu=None):
        if state.ndim != 4 or state.shape[1:] != (self.channels, 128, 128):
            raise ValueError("Expected standardized state [B,C,128,128]")
        if self.method == "fields" and mu is not None:
            constants = mu[:, :, None, None].expand(-1, -1, 128, 128)
            state = torch.cat([state, constants], dim=1)
        # [B,time,fields,components,depth,y,x]
        return state[:, None, :, None, None].contiguous()

    def _identify(self, module, args):
        x, = args
        return (x + self.slots[:x.size(1)].to(x.dtype),)

    def _condition(self, stack, embedding):
        # Hooks live only for this forward. The copy is built before installing
        # any hooks. The original residuals, attention and decoding run unchanged.
        def on(module, fn):
            stack.callback(module.register_forward_hook(fn).remove)

        blocks = self.base.transformer_blocks
        if self.method == "additive":
            shift = self.projections[0](embedding)
            on(self.base.pos_encoding, lambda module, args, pos: pos + shift)
        elif self.method == "adaln":
            def modulate(layer):
                scale, shift = layer(embedding).chunk(2, dim=-1)
                return lambda module, args, norm: (1 + scale) * norm + shift

            for i, block in enumerate(blocks):
                on(block.norm1, modulate(self.projections[2*i]))
                on(block.norm2, modulate(self.projections[2*i+1]))
        elif self.method == "controlnet":
            branch = None

            def inject(copy_block, projection):
                def hook(module, args, output):
                    nonlocal branch
                    tokens, grid = args
                    if branch is None:
                        branch = tokens + embedding
                    branch = copy_block(branch, grid)
                    return output + projection(branch)
                return hook

            for block, copy, proj in zip(blocks, self.copy_blocks, self.projections, strict=True):
                on(block, inject(copy, proj))

    def forward(self, state, mu=None):
        """mu=None is the identity-aware unconditioned reference for parity tests."""
        with ExitStack() as stack:
            if self.slots is not None:
                fusion = self.base.patch_embedding.field_attn
                stack.callback(fusion.register_forward_pre_hook(self._identify).remove)
            if mu is not None and self.method != "fields":
                self._condition(stack, self.encoder(mu)[:, None, None, :])
            _, _, out = self.base(self.volume(state, mu))
        # Direct next-state prediction. Extra field slices never enter loss or feedback.
        return out[:, :self.channels, 0, 0].float()

    def step(self, state, mu):
        if mu.shape != (len(state), 3):
            raise ValueError("Expected standardized mu [B,3]")
        return self(state, mu)


def build(pde, method, init, seed, checkpoint=None, frozen=False):
    base, provenance = native(seed, init, checkpoint)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(10000 + seed)
        model = Conditioned(base, 2 if pde == "wave" else 1, method, frozen)
    return model, provenance
