
def precision_at_k(retrieved_ids, relevant_ids, k=3):
    """Calculate relevant results among the actual retrieved results."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    relevant = set(relevant_ids)
    retrieved = retrieved_ids[:k]

    if not retrieved:
        return 0.0

    relevant_count = sum(
        1 for item in retrieved if item in relevant
    )

    return relevant_count / len(retrieved)


def recall_at_k(retrieved_ids, relevant_ids, k=3):
    """Calculate the proportion of relevant results found in the top K."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    retrieved = retrieved_ids[:k]

    relevant_count = sum(
        1 for item in retrieved if item in relevant
    )

    return relevant_count / len(relevant)


def mean_reciprocal_rank(retrieved_ids, relevant_ids):
    """Calculate the reciprocal rank of the first relevant result."""

    relevant = set(relevant_ids)

    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant:
            return 1 / rank

    return 0.0
