"""CPU-only regression and numerical acceptance checks."""
from itertools import product

import numpy as np
import pytest

import checks
import data
import solver
import variation


def test_fourier_modes():
    checks.check_modes()


@pytest.mark.parametrize("pde", data.PDES)
def test_acceptance(pde):
    assert len(checks.check_corners(pde)["corners"]) == 8
    response, _ = checks.check_response(pde)
    assert not response["near_zero_indices"]


@pytest.mark.parametrize("pde", data.PDES)
@pytest.mark.parametrize("level", [1, 2, 3])
def test_crossed_design(pde, level):
    plan = variation.expanded_plan(pde, level)
    assert [len(s["ic_id"]) for s in plan["splits"].values()] == [1024, 128, 512, 512, 512]
    pairs = set()
    for name, rows in plan["splits"].items():
        ics, bank = variation.DESIGN[name]
        mu = plan["banks"][bank]["mu"]
        expected = list(product(ics, range(len(mu))))
        assert list(zip(rows["ic_id"], rows["param_id"])) == expected
        assert rows["mu"] == [mu[j] for _, j in expected]
        pairs.update((ic, *mu[j]) for ic, j in expected)
    assert len(pairs) == 2688
    cube = np.array(plan["banks"]["C"]["q"][:2**level])
    for j in plan["active"]:
        high = cube[cube[:, j] == 0.75]
        low = cube[cube[:, j] == 0.25]
        np.testing.assert_array_equal(high - low, np.tile(np.eye(3)[j] / 2, (2**(level-1), 1)))


def test_overlap_fails(monkeypatch):
    monkeypatch.setitem(variation.DESIGN, "val", (range(4), "A"))
    with pytest.raises(ValueError, match="Repeated trajectory"):
        variation.expanded_plan("wave", 1)


def test_reproducible_files_and_train_only_statistics(tmp_path, monkeypatch):
    # Only two ICs for this I/O test. No change to the reference grid or physics.
    splits = {"train": ([0], "A"), "val": ([16], "B")}
    monkeypatch.setattr(data, "SPLITS", tuple(splits))
    plan = data.design("advdiff", points=variation.banks((0,1,2)), splits_plan=splits)
    def generate(folder, pde, workers=1):
        return data.generate(folder, pde, workers, plan=plan)
    root = tmp_path / "first"
    digest = generate(root, "advdiff", workers=2)
    assert digest == generate(root, "advdiff")
    assert digest == generate(tmp_path / "other", "advdiff", workers=1)
    rows = data.load_split(root, "advdiff", "train")
    stats = data.load_stats(root, "advdiff")
    assert rows["states"].dtype == np.float32
    assert rows["states"].shape == (32, 20, 1, 128, 128)
    np.testing.assert_array_equal(rows["times"], np.arange(20) * solver.DT["advdiff"])
    for name, arr, axes in [("state", rows["states"], (0, 1, 3, 4)), ("mu", rows["mu"], 0)]:
        for kind, fn in [("mean", np.mean), ("std", np.std)]:
            reference = fn(arr, axis=axes, dtype=np.float64)
            np.testing.assert_allclose(stats[f"{name}_{kind}"], reference, atol=1e-14)
    rows["states"][0, 0] = 500
    unchanged = data.load_split(root, "advdiff", "train")
    np.testing.assert_array_equal(unchanged["states"][0, 0],
                                  solver.initial_state("advdiff", 0).astype(np.float32))
    # The manifest and split checksums must both protect the completed dataset.
    with (root / "advdiff" / "val.npy").open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="Corrupt split"):
        generate(root, "advdiff")
    with (root / "advdiff" / "manifest.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="Manifest checksum"):
        data.fingerprint(root, "advdiff")
