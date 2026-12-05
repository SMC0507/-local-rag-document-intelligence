
import sys
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Import project modules
from rag_pipeline import generate_answer_with_sources

from evaluation import (
    precision_at_k,
    recall_at_k,
    mean_reciprocal_rank
)

from answer_evaluation import evaluate_answer_quality

from tests.evaluation_dataset import EVALUATION_DATASET


def evaluate_rag_system(k=3):

    precision_scores = []
    recall_scores = []
    mrr_scores = []

    faithfulness_scores = []
    relevance_scores = []

    print("\nCOMPLETE RAG SYSTEM EVALUATION")
    print("=" * 55)

    for item in EVALUATION_DATASET:

        question = item["question"]
        reference_answer = item["reference_answer"]

        # STEP 1: Generate answer and retrieve sources
        result = generate_answer_with_sources(
            question,
            top_k=k
        )

        answer = result["answer"]
        sources = result["sources"]

        # STEP 2: Prepare retrieved page identifiers
        retrieved_pages = list(dict.fromkeys(
            (source["source"], source["page"])
            for source in sources
        ))

        relevant_pages = [
            (page["source"], page["page"])
            for page in item["relevant_pages"]
        ]

        # STEP 3: Calculate retrieval metrics
        precision = precision_at_k(
            retrieved_pages, relevant_pages, k
        )

        recall = recall_at_k(
            retrieved_pages, relevant_pages, k
        )

        mrr = mean_reciprocal_rank(
            retrieved_pages, relevant_pages
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        mrr_scores.append(mrr)

        # STEP 4: Prepare retrieved context
        context = "\n\n".join(
            source["text"] for source in sources
        )

        print("\n" + "=" * 55)
        print("QUESTION:", question)

        print("\nGENERATED ANSWER:")
        print(answer)

        print("\nRETRIEVED SOURCES:")

        for source in sources:
            print(
                f"File: {source['source']} | "
                f"Page: {source['page']} | "
                f"Similarity: {source.get('similarity_score')}"
            )

        print("\nRETRIEVAL METRICS:")
        print(f"Precision@{k}: {precision:.3f}")
        print(f"Recall@{k}:    {recall:.3f}")
        print(f"MRR:           {mrr:.3f}")

        # STEP 5: Evaluate answer quality
        if context.strip():

            quality = evaluate_answer_quality(
                question=question,
                context=context,
                answer=answer,
                reference_answer=reference_answer
            )

            faithfulness = quality["faithfulness"]["score"]
            relevance = quality["answer_relevance"]["score"]

        else:
            faithfulness = 0
            relevance = 0

        faithfulness_scores.append(faithfulness)
        relevance_scores.append(relevance)

        print("\nANSWER QUALITY:")
        print(f"Faithfulness: {faithfulness}/5")
        print(f"Relevance:    {relevance}/5")

    # STEP 6: Calculate final averages
    total = len(EVALUATION_DATASET)

    if total == 0:
        raise ValueError("Evaluation dataset is empty.")

    print("\n\n" + "=" * 55)
    print("FINAL RAG EVALUATION REPORT")
    print("=" * 55)

    print("\nRETRIEVAL PERFORMANCE")

    print(
        f"Average Precision@{k}: "
        f"{sum(precision_scores) / total:.3f}"
    )

    print(
        f"Average Recall@{k}: "
        f"{sum(recall_scores) / total:.3f}"
    )

    print(
        f"Mean Reciprocal Rank: "
        f"{sum(mrr_scores) / total:.3f}"
    )

    print("\nANSWER QUALITY")

    print(
        f"Average Faithfulness: "
        f"{sum(faithfulness_scores) / total:.2f}/5"
    )

    print(
        f"Average Answer Relevance: "
        f"{sum(relevance_scores) / total:.2f}/5"
    )

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    evaluate_rag_system(k=3)
