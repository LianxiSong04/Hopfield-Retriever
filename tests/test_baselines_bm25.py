from hopfield_rag.baselines import BM25Retriever


def test_bm25_ranks_lexical_match_first():
    docs = [
        "The quick brown fox jumps over the lazy dog.",
        "Hopfield networks store patterns as attractors of an energy function.",
        "Stock markets fell sharply on inflation fears.",
    ]
    bm25 = BM25Retriever()
    bm25.fit(docs)
    idx, scores = bm25.search(["energy attractors hopfield"], top_k=2)
    assert idx.shape == (1, 2)
    assert idx[0, 0] == 1
    assert scores[0, 0] > scores[0, 1]
