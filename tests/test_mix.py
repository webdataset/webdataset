import numpy as np
import pytest

import webdataset as wds


def test_reader1():
    dataset = wds.DataPipeline(
        wds.SimpleShardList("testdata/imagenet-000000.tgz"),
        wds.tarfile_samples,
    )
    result = list(iter(dataset))
    assert len(result) == 47


def test_rr():
    dataset = wds.DataPipeline(
        wds.SimpleShardList("testdata/imagenet-000000.tgz"),
        wds.tarfile_samples,
    )
    mix = wds.RoundRobin([dataset, dataset])
    result = list(iter(mix))
    assert len(result) == 47 * 2
    dataset = wds.DataPipeline(
        wds.SimpleShardList("testdata/imagenet-000000.tgz"),
        wds.tarfile_samples,
    )
    mix = wds.RoundRobin([dataset, dataset, dataset])
    result = list(iter(mix))
    assert len(result) == 47 * 3
    mix = wds.FluidWrapper(wds.RoundRobin([dataset, dataset, dataset])).shuffle(10)
    result = list(iter(mix))
    assert len(result) == 47 * 3
    mix = wds.RoundRobin([np.full(2, 2), np.full(1, 1), np.full(3, 3)], longest=True)
    result = list(iter(mix))
    assert (result == np.array([2, 1, 3, 2, 3, 3])).all()


def test_rs():
    dataset = wds.DataPipeline(
        wds.SimpleShardList("testdata/imagenet-000000.tgz"),
        wds.tarfile_samples,
    )
    mix = wds.RandomMix([dataset, dataset], longest=True)
    result = list(iter(mix))
    assert len(result) == 47 * 2


@pytest.mark.quick
def test_random_mix_upper_bound(monkeypatch):
    # Seven normalized weights sum to slightly less than one in float64.
    monkeypatch.setattr("random.random", lambda: 1.0 - 2**-53)
    mix = wds.RandomMix([[i] for i in range(7)])
    assert list(mix) == [6]


@pytest.mark.quick
@pytest.mark.parametrize("longest", [False, True])
def test_random_mix_weighted_exhaustion(monkeypatch, longest):
    draws = iter([0.75, 0.1, 0.2, 0.05, 0.8, 0.9])
    monkeypatch.setattr("random.random", lambda: next(draws))
    weights = [1, 3]
    mix = wds.RandomMix([["a"], ["b", "c", "d"]], probs=weights, longest=longest)
    assert list(mix) == (["b", "a", "c", "d"] if longest else ["b", "a"])
    assert weights == [1, 3]
