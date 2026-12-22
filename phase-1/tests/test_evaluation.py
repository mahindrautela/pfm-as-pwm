"""Regression tests for free-running evaluation and reporting."""
import json
from itertools import product

import numpy as np
import pytest
import torch

from evaluate import (_finite, derangement, predict, relative_errors, response_summary,
                      response_terms, summarize)


class Step(torch.nn.Module):
    def step(self, state, mu):
        return state + mu[:, 0, None, None, None]


def test_rollout_ignores_future_and_reinserts_standardized_mu():
    x = np.zeros((3, 20, 1, 4, 4), np.float32)
    x[:, 0] = 5
    stats = dict(state_mean=[1], state_std=[2], mu_mean=[1]*3, mu_std=[4]*3)
    args = (np.full((3, 3), 5.), stats, "cpu", 2)
    pred = predict(Step(), x, *args)
    x[:, 1:] = np.nan
    np.testing.assert_array_equal(pred, predict(Step(), x, *args))
    np.testing.assert_array_equal(pred[:, :, 0, 0, 0],
                                  np.tile(5 + 2*np.arange(1, 20), (3, 1)))
    np.testing.assert_array_equal(predict(None, x, *args), np.full_like(pred, 5.))


def test_no_space_time_channel_pooling_or_clipping():
    truth = np.ones((2, 19, 2, 2, 2)) * [1., 3.]
    truth[:, :, 1] *= 100
    pred = truth.copy()
    pred[:, :, 0] *= 3
    scores = summarize(relative_errors(pred, truth))
    assert scores["mean"] == pytest.approx(1.)
    assert scores["channel_mean"] == pytest.approx([2., 0.])
    pred[0, 0, 0] *= 1000
    finite = summarize(relative_errors(pred, truth))
    assert finite["mean"] > 10
    assert finite["failure_rate"] == .5 and finite["divergent"] == 1
    pred[1, 0, 0] = np.nan
    failed = _finite(summarize(relative_errors(pred, truth)))
    assert failed["mean"] is None and failed["nonfinite"] == 1
    assert failed["failure_rate"] == 1
    json.dumps(failed, allow_nan=False)


def test_response_axis_scaling_and_signal():
    mu = np.array(list(product([0., 1.], repeat=3)))
    truth = (mu @ [1., 2., 0.])[:, None, None, None, None]
    truth = np.repeat(np.concatenate((truth, 100*truth), axis=2), 19, axis=1)

    def response(*predictions):
        terms = [response_terms(p, truth, mu, [1., 100.]) for p in predictions]
        return response_summary("wave", terms)

    blind = np.zeros_like(truth)
    assert response(blind)["cx"]["r"] == 1
    assert response(truth)["cy"]["r"] == 0
    partial = truth.copy()
    partial[:, :, 1] = 0
    assert response(partial)["cx"]["r"] == pytest.approx(np.sqrt(.5))
    both = response(truth, blind)
    assert both["cx"]["r"] == pytest.approx(np.sqrt(.5))
    assert both["cy"]["denominator"] == 8 * 19 * (2**2 + 2**2)
    assert both["gamma"]["negligible"] and both["gamma"]["r"] is None


def test_derangement_stays_within_ic():
    ids, params = np.array([1, 2, 2, 1, 2]), np.array([1, 3, 1, 2, 2])
    order = derangement(ids, params)
    assert np.all(ids == ids[order]) and np.all(params != params[order])
    np.testing.assert_array_equal(order, [3, 2, 4, 0, 1])


