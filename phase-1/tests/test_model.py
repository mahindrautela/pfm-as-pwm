"""CPU checks against the actual LANL Ti model at production resolution."""
from pathlib import Path

import pytest
import torch
from morph_pde import MORPH

from model import METHODS, build
import weights

OFFICIAL = Path(__file__).resolve().parents[1] / "deps" / Path(weights.FILE).name
ZERO_PATHS = ("additive", "adaln", "controlnet")


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(3)
    yield
    torch.set_num_threads(old)


def inputs(channels=1):
    generator = torch.Generator().manual_seed(177)
    state = torch.randn(2, channels, 128, 128, generator=generator)
    mu = torch.tensor([[-0.1, 1., 1.25], [1.6, -0.8, -1.1]])
    return state, mu


def assert_no_adapters(net):
    layers = [m for m in net.modules() if hasattr(m, "rank")]
    assert layers
    for layer in layers:
        assert layer.rank == 0
        assert layer.A is None and layer.B is None


def test_scratch_is_native_random_initialization(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Scratch initialization accessed pretrained weights")

    monkeypatch.setattr(weights, "verify", fail)
    monkeypatch.setattr(weights, "urlopen", fail)
    monkeypatch.setattr(torch, "load", fail)
    net, info = build("advdiff", "controlnet", "scratch", seed=5, checkpoint=OFFICIAL)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(5)
        reference = MORPH(**info["constructor"])
    torch.testing.assert_close(net.base.state_dict(), reference.state_dict(), rtol=0, atol=0)
    assert_no_adapters(net)
    assert info["active_adapters"] == 0
    assert net.counts()["total"] == net.counts()["trainable"]


def test_pretrained_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        weights.resolve(directory=tmp_path, offline=True)
    with pytest.raises(ValueError, match="requires"):
        weights.native(0, "pretrained")
    wrong = tmp_path / Path(weights.FILE).name
    wrong.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        weights.native(0, "pretrained", checkpoint=wrong)


def assert_independent_copy(net):
    base, copied = net.base.transformer_blocks, net.copy_blocks
    torch.testing.assert_close(copied.state_dict(), base.state_dict(), rtol=0, atol=0)
    storage = {p.untyped_storage().data_ptr() for p in net.base.parameters()}
    assert all(p.untyped_storage().data_ptr() not in storage for p in copied.parameters())


def has_signal(layer):
    grads = [p.grad for p in layer.parameters() if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads)
    return any(g.abs().max() > 0 for g in grads)


@pytest.mark.parametrize("method", ZERO_PATHS)
def test_native_parity_and_gradient_routing(method):
    net, _ = build("advdiff", method, "scratch", seed=0)
    net.eval()
    state, mu = inputs()
    volume = state[:, None, :, None, None]
    with torch.no_grad():
        expected = net.base(volume)[2][:, :, 0, 0]
        assert expected.shape == state.shape and torch.isfinite(expected).all()
        assert torch.equal(net.step(state, mu), expected)
        assert torch.equal(net.step(state, mu.flip(1)), expected)

    depth = len(net.base.transformer_blocks)
    assert len(net.projections) == {"additive": 1, "adaln": 2 * depth, "controlnet": depth}[method]
    assert all(torch.count_nonzero(p) == 0 for p in net.projections.parameters())
    if method == "controlnet":
        assert_independent_copy(net)

    # Update only the connectors to isolate the route from the loss to the encoder.
    optimizer = torch.optim.AdamW(net.projections.parameters(), lr=3e-4)
    (net.step(state, mu) - state).square().mean().backward()
    for layer in net.projections:
        assert has_signal(layer) and layer.weight.grad.abs().max() > 0
    assert all(has_signal(layer) for layer in net.base.transformer_blocks)
    assert not has_signal(net.encoder)
    if method == "controlnet":
        assert not has_signal(net.copy_blocks)
    optimizer.step()
    net.zero_grad(set_to_none=True)
    output = net.step(state, mu)
    (output - state).square().mean().backward()
    assert has_signal(net.encoder[0]) and has_signal(net.encoder[-1])
    if method == "controlnet":
        assert all(has_signal(block) for block in net.copy_blocks)
    with torch.no_grad():
        assert (net.step(state, mu) - net.step(state, mu.flip(1))).abs().max() > 1e-5
        # Forward hooks must leave direct native calls unchanged.
        assert torch.equal(net.base(volume)[2][:, :, 0, 0], expected)


@pytest.mark.parametrize("method", METHODS)
@torch.no_grad()
def test_wave_field_identity_and_native_decoder(method):
    net, _ = build("wave", method, "scratch", seed=0)
    net.eval()
    state, mu = inputs(channels=2)
    volume = net.volume(state, mu)
    assert volume.shape == (2, 1, 5 if method == "fields" else 2, 1, 1, 128, 128)
    swapped = net.volume(state.flip(1), mu)
    # The unmodified field attention is permutation invariant up to roundoff.
    original = net.base(volume)[0]
    torch.testing.assert_close(original, net.base(swapped)[0], atol=1e-6, rtol=1e-6)

    # Apply identity explicitly before fusion and read dynamic output slices directly.
    fusion = net.base.patch_embedding.field_attn
    with fusion.register_forward_pre_hook(lambda _, args: (args[0] + net.slots,)):
        expected = net.base(volume)[2][:, :2, 0, 0]
    actual = net.step(state, mu)
    assert torch.equal(actual, expected)
    assert (net.step(state.flip(1), mu) - actual).abs().max() > 1e-5


def test_parameter_constants_and_slot_identity():
    net, _ = build("wave", "fields", "scratch", seed=0)
    net.eval()
    state, mu = inputs(channels=2)
    mu.requires_grad_()
    broadcast = net.volume(state, mu)[:, 0, 2:, 0, 0]
    assert torch.equal(broadcast, mu[:, :, None, None].expand_as(broadcast))
    # Inspect native projected tokens before adding IDs. Each constant must retain
    # information about its value and exchange its place when its coordinate moves.
    captured = []
    projection = net.base.patch_embedding.projection
    with projection.register_forward_hook(lambda _, args, out: captured.append(out.detach())):
        original = net.step(state, mu)
        with torch.no_grad():
            exchanged = net.step(state, mu.flip(1))
    before, after = (x[:, 2:] for x in captured)
    torch.testing.assert_close(after, before.flip(1))
    assert (after - before).abs().max() > 1e-5
    assert (exchanged - original).abs().max() > 1e-5
    original.square().mean().backward()
    assert (net.slots.grad.abs().sum(dim=1) > 0).all()
    assert (mu.grad.abs() > 0).all()
    with torch.no_grad():
        net.slots.zero_()
        torch.testing.assert_close(net.step(state, mu), net.step(state, mu.flip(1)),
                                   atol=5e-6, rtol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_frozen_representation_control(method):
    net, _ = build("wave", method, "scratch", seed=0, frozen=True)
    for name, param in net.named_parameters():
        assert param.requires_grad == (not name.startswith("base.") or name.startswith("base.decoder."))
    assert 0 < net.counts()["trainable"] < net.counts()["total"]


@pytest.mark.skipif(not OFFICIAL.is_file(), reason="No local official Ti FM checkpoint")
@pytest.mark.parametrize("method", METHODS)
def test_official_weights_and_matched_new_layers(method):
    pretrained, info = build("wave", method, "pretrained", seed=1, checkpoint=OFFICIAL)
    scratch, _ = build("wave", method, "scratch", seed=1)
    assert info["sha256"] == weights.SHA256
    assert info["missing"] == info["unexpected"] == info["adaptations"] == []
    assert_no_adapters(pretrained)
    assert pretrained.counts() == scratch.counts()
    assert not torch.equal(pretrained.base.decoder.linear.weight, scratch.base.decoder.linear.weight)
    if method == "controlnet":
        assert_independent_copy(pretrained)
    for name, param in pretrained.named_parameters():
        if not name.startswith(("base.", "copy_blocks.")):
            assert torch.equal(param, scratch.get_parameter(name))
    state, mu = inputs(channels=2)
    with torch.no_grad():
        pretrained.eval()
        prediction = pretrained.step(state, mu)
        assert prediction.shape == state.shape and torch.isfinite(prediction).all()
        if method in ZERO_PATHS:
            assert torch.equal(prediction, pretrained(state))
