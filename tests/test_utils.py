import pytest

from webdataset import utils


def test_repeatedly():
    assert len(list(utils.repeatedly(range(3), nepochs=7))) == 21


def test_repeatedly2():
    assert len(list(utils.repeatedly(range(3), nbatches=10))) == 10


def test_repeatedly3():
    assert len(list(utils.repeatedly([[[1, 1], [2, 2]]] * 3, nsamples=10))) == 5


@pytest.mark.quick
def test_boundary_explicit_weight():
    data = [([0], [1, 2, 3]), ([1], [4, 5, 6])]
    got = list(utils.repeatedly(data, nsamples=4, batchsize=lambda b: len(b[1])))
    assert got == data


@pytest.mark.quick
def test_boundary_dict_batch():
    data = [{"ids": [1, 2]}, {"ids": [3]}, {"ids": [4]}]
    got = list(utils.repeatedly(data, nsamples=3, batchsize=lambda b: len(b["ids"])))
    assert got == data[:2]


@pytest.mark.quick
def test_boundary_default_weight():
    data = [([0, 1],), ([2, 3],), ([4],)]
    assert list(utils.repeatedly(data, nsamples=3)) == data[:2]
