import math

from hopfield_rag.metrics import auroc, evaluate_run


def test_ndcg_recall_mrr_hand_computed():
    qrels = {"q1": {"d1": 2, "d2": 1, "d9": 0}}
    run = {"q1": ["d3", "d1", "d2"]}
    mean, per = evaluate_run(run, qrels, ks=(3,))
    dcg = 2 / math.log2(3) + 1 / math.log2(4)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert math.isclose(per["q1"]["ndcg@3"], dcg / idcg)
    assert per["q1"]["recall@3"] == 1.0
    assert per["q1"]["mrr@10"] == 0.5
    assert per["q1"]["n_relevant"] == 2
    assert mean["n_queries"] == 1


def test_queries_without_positive_judgements_are_skipped():
    qrels = {"q1": {"d1": 1}, "q2": {"d1": 0}}
    run = {"q1": ["d1"], "q2": ["d1"], "q3": ["d1"]}
    mean, per = evaluate_run(run, qrels, ks=(1,))
    assert set(per) == {"q1"}
    assert mean["ndcg@1"] == 1.0


def test_identical_ids_are_dropped():
    qrels = {"q1": {"d1": 1}}
    run = {"q1": ["q1", "d1"]}
    mean_drop, _ = evaluate_run(run, qrels, ks=(1,), ignore_identical_ids=True)
    mean_keep, _ = evaluate_run(run, qrels, ks=(1,), ignore_identical_ids=False)
    assert mean_drop["ndcg@1"] == 1.0
    assert mean_keep["ndcg@1"] == 0.0


def test_auroc():
    assert auroc([3, 4, 5], [0, 1, 2]) == 1.0
    assert auroc([0, 1, 2], [3, 4, 5]) == 0.0
    assert math.isclose(auroc([1, 2], [1, 2]), 0.5)
