import numpy as np
import pytest

from hopfield_rag.baselines import dense_retrieve, rocchio_prf
from hopfield_rag.hopfield import ModernHopfieldNetwork, normalize_rows


@pytest.fixture
def memories():
    rng = np.random.default_rng(0)
    return normalize_rows(rng.normal(size=(200, 16)).astype(np.float32))


@pytest.fixture
def queries(memories):
    rng = np.random.default_rng(1)
    noisy = memories[:20] + 0.3 * rng.normal(size=(20, 16)).astype(np.float32)
    return normalize_rows(noisy)


def test_alpha_one_matches_dense(memories, queries):
    net = ModernHopfieldNetwork(beta=8.0)
    net.fit(memories)
    results, _ = net.retrieve_batch(queries, top_k=5, anchor_weights=[1.0])
    idx, _ = results[1.0]
    dense_idx, _ = dense_retrieve(queries, memories, top_k=5)
    assert np.array_equal(idx, dense_idx)


def test_large_beta_converges_to_nearest_memory(memories, queries):
    net = ModernHopfieldNetwork(beta=200.0, max_iter=50)
    net.fit(memories)
    trace = net.update(queries)
    nearest = memories[(queries @ memories.T).argmax(axis=1)]
    cos = np.sum(trace.state * nearest, axis=1)
    assert np.all(cos > 0.999)


def test_energy_does_not_increase_under_update(memories, queries):
    net = ModernHopfieldNetwork(beta=4.0)
    net.fit(memories)
    trace = net.update(queries)
    assert np.all(trace.energy <= trace.energy_query + 1e-5)


def test_energy_is_lower_for_stored_pattern_than_random(memories):
    net = ModernHopfieldNetwork(beta=8.0)
    net.fit(memories)
    rng = np.random.default_rng(2)
    random_state = normalize_rows(rng.normal(size=(1, 16)))
    assert net.energy(memories[:1])[0] < net.energy(random_state)[0]


def test_single_and_batch_retrieve_agree(memories, queries):
    net = ModernHopfieldNetwork(beta=8.0, query_anchor_weight=0.5)
    net.fit(memories)
    single = net.retrieve(queries[0], top_k=5)
    batch, _ = net.retrieve_batch(queries[:1], top_k=5, anchor_weights=[0.5])
    assert [r.index for r in single] == batch[0.5][0][0].tolist()


def test_trace_shapes_and_iterations(memories, queries):
    net = ModernHopfieldNetwork(beta=8.0, max_iter=7)
    net.fit(memories)
    trace = net.update(queries)
    assert trace.state.shape == queries.shape
    assert trace.iterations.max() <= 7
    assert np.all(trace.drift >= -1e-6)


def test_rocchio_zero_feedback_equals_dense(memories, queries):
    idx_prf, _ = rocchio_prf(queries, memories, top_k=5, feedback_depth=3, feedback_weight=0.0)
    idx_dense, _ = dense_retrieve(queries, memories, top_k=5)
    assert np.array_equal(idx_prf, idx_dense)
