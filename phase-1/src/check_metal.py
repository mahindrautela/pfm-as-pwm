"""Compare native and depth-one tokenizers with both precision policies on Metal."""
import torch
from model import build, use_depth_one_conv
from training import dump, Transitions
from weights import resolve


def compare(pde, init, bf16):
    torch.manual_seed(0)
    model, _ = build(pde, "fields", init, 0, resolve(offline=True) if init == "pretrained" else None)
    model.to("mps").eval()
    state, mu, target = [t[None].to("mps") for t in Transitions("data/4x/vary3", pde)[5*19]]

    def run():
        model.zero_grad(set_to_none=True)
        with torch.autocast("mps", dtype=torch.bfloat16, enabled=bf16):
            pred = model.step(state, mu)
        (pred - target).square().mean().backward()
        grad = torch.cat([p.grad.detach().flatten().cpu()
                          for p in model.base.patch_embedding.conv_features.parameters()])
        return pred.detach().cpu(), grad

    original = run()
    use_depth_one_conv(model)
    optimized = run()
    out = dict(pde=pde, init=init, bf16=bf16)
    for key, a, b in zip(("prediction", "conv_gradient"), original, optimized):
        out[key] = dict(relative_l2=float((a-b).norm()/a.norm()), max_abs=float((a-b).abs().max()))
    print(out, flush=True)
    return out


if __name__ == "__main__":
    rows = [compare(e, i, b) for b in (False, True) for e in ("advdiff", "wave")
            for i in ("scratch", "pretrained")]
    dump("reports/metal-convolution.json", rows)
