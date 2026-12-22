"""Resolve and verify the *native*, unconditioned LANL Ti FM AR(1) model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen

import morph_pde
from morph_pde import MORPH
from morph_pde.config.argument_parser import MORPH_MODELS
import torch

COMMIT = "667a5bd2e6504bcd18c8c7ee5c53be344ed3e996"
REVISION = "131d8069aa4b0756091b0168e46f07a605ed5514"
FILE = "models/FM/morph-Ti-FM-max_ar1_ep225.pth"
URL = f"https://huggingface.co/mahindrautela/MORPH/resolve/{REVISION}/{FILE}"
SHA256 = "e3f8f300b11488fcd5c81ff99d33d5f63e1536acbe8afdd321eb6c91f74ec4c3"


def upstream():
    checkout = Path(morph_pde.__file__).resolve().parents[2]
    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain", "--", "src/morph_pde"):
        raise RuntimeError(f"Install a clean editable LANL/MORPH checkout at {COMMIT}")
    return COMMIT


def verify(path):
    with Path(path).open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != SHA256:
        raise ValueError(f"Expected Ti FM AR(1) SHA-256 {SHA256}, got {actual} at {path}")
    return Path(path)


def resolve(local=None, directory=Path("deps"), offline=False):
    if local is not None:
        return verify(local)
    path = Path(directory) / Path(FILE).name
    if not path.is_file():
        if offline:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial")
        with urlopen(URL, timeout=180) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        verify(tmp).replace(path)
    return verify(path)


def native(seed, init, checkpoint=None):
    """Scratch never opens a checkpoint. Ignore the FM optimizer and scheduler."""
    if init not in ("scratch", "pretrained"):
        raise ValueError(init)
    filters, dim, heads, depth, mlp = MORPH_MODELS["Ti"]
    options = dict(patch_size=8, dim=dim, heads=heads, depth=depth, mlp_dim=mlp,
                   conv_filter=filters, heads_xa=32, max_components=3, max_fields=3,
                   max_patches=4096, max_ar=1, dropout=0.1, emb_dropout=0.1,
                   lora_r_attn=0, lora_r_mlp=0, lora_p=0., model_size="Ti")
    info = dict(morph_commit=upstream(), constructor=options, init=init, adaptations=[])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        base = MORPH(**options)
    if any(getattr(m, "rank", 0) != 0 for m in base.modules()):
        raise ValueError("Low-rank adapters must be inactive")
    info.update(native_parameters=sum(p.numel() for p in base.parameters()), active_adapters=0)
    if init == "pretrained":
        if checkpoint is None:
            raise ValueError("Pretrained initialization requires the official checkpoint")
        ckpt = torch.load(verify(checkpoint), map_location="cpu", weights_only=True)
        state = ckpt["model_state_dict"]
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "module.")
        # strict=True enumerates every discrepancy and aborts before conditioning.
        changes = base.load_state_dict(state, strict=True)
        info.update(hf_revision=REVISION, file=FILE, sha256=SHA256, stored_epoch=ckpt["epoch"],
                    state_tensors=len(state), stripped_prefix="module.",
                    missing=changes.missing_keys, unexpected=changes.unexpected_keys)
    return base, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights-dir", type=Path, default=Path("deps"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    path = resolve(args.checkpoint, args.weights_dir, args.offline)
    model, info = native(0, "pretrained", path)
    with torch.no_grad():
        for n in (1, 2):
            _, _, out = model.eval()(torch.zeros(1, 1, n, 1, 1, 128, 128))
            assert out.shape == (1, n, 1, 1, 128, 128) and torch.isfinite(out).all()
    print(json.dumps(info, indent=2))
