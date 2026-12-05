
import pytest

from src.evaluation import (
    precision_at_k,
    recall_at_k,
    mean_reciprocal_rank
)


def test_precision_at_k():

    retrieved = ["A", "B", "C"]
    relevant = ["A", "C"]

    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)


def test_recall_at_k():

    retrieved = ["A", "B", "C"]
    relevant = ["A", "C", "D"]

    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)


def test_mean_reciprocal_rank():

    retrieved = ["A", "B", "C"]
    relevant = ["C"]

    assert mean_reciprocal_rank(retrieved, relevant) == pytest.approx(1 / 3)


def test_no_relevant_results():

    retrieved = ["A", "B", "C"]
    relevant = ["D"]

    assert precision_at_k(retrieved, relevant, 3) == 0
    assert recall_at_k(retrieved, relevant, 3) == 0
    assert mean_reciprocal_rank(retrieved, relevant) == 0


def test_invalid_k_raises_error():

    with pytest.raises(ValueError):
        precision_at_k(["A"], ["A"], k=0)

    with pytest.raises(ValueError):
        recall_at_k(["A"], ["A"], k=0)
