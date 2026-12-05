
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from answer_evaluation import evaluate_answer_quality


question = "What does a document loader do?"

context = """
A document loader reads a file and makes its contents
available to the application.
"""

answer = """
A document loader reads a file and makes its contents
available to the application.
"""

reference_answer = """
A document loader reads a file and makes its contents
available to the application.
"""


result = evaluate_answer_quality(
    question=question,
    context=context,
    answer=answer,
    reference_answer=reference_answer
)

print("\nANSWER QUALITY EVALUATION")
print("=" * 40)

for metric, details in result.items():

    print(f"\n{metric.upper()}")
    print("Score:", details["score"], "/ 5")
    print("Reason:", details["reason"])
