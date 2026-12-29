import pytest

from webdataset import LMDBCached

pytestmark = pytest.mark.quick


@pytest.fixture
def cache(tmp_path):
    pytest.importorskip("lmdb")
    stage = LMDBCached(str(tmp_path / "samples"), map_size=1 << 24, chunksize=2)
    try:
        yield stage
    finally:
        stage.db.close()


def test_replay_preserves_keys_across_shards(cache):
    samples = [
        {"__url__": "first.tar", "__key__": "001", "txt": b"one"},
        {"__url__": "first.tar", "__key__": "002", "txt": b"two"},
        {"__url__": "second.tar", "__key__": "001", "txt": b"three"},
    ]
    assert list(cache.run(samples)) == samples
    assert list(cache.run([])) == samples


def test_replay_preserves_numeric_order_for_unkeyed_samples(cache):
    samples = list(range(13))
    assert list(cache.run(samples)) == samples
    assert list(cache.run([])) == samples


def test_shorter_retry_ignores_unfinished_cache_tail(cache):
    first = cache.run(range(8))
    for _ in range(4):
        next(first)
    first.close()
    assert not cache.is_complete()

    assert list(cache.run([42])) == [42]
    assert list(cache.run([])) == [42]


def test_sample_cannot_publish_completion_marker(cache):
    samples = [{"__key__": "_"}, {"__key__": "second"}]
    first = cache.run(samples)
    assert next(first) == samples[0]
    assert next(first) == samples[1]
    assert not cache.is_complete()
    assert list(first) == []
    assert cache.is_complete()
    assert list(cache.run([])) == samples


def test_replay_reads_legacy_complete_cache(cache):
    sample = {"__key__": "existing"}
    cache.add_samples([("existing", sample)])
    with cache.db.begin(write=True) as txn:
        txn.put(b"_", b"1")
    assert list(cache.run([])) == [sample]
