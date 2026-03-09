import re


def extract_last_after_hashes(text: str) -> str | None:
    """
    Return substring following the last occurrence of ``####``.
    """
    matches = re.findall(r"####\s*(.+)", text)
    return matches[-1] if matches else None


def extract_last_boxed(text: str) -> str | None:
    """
    Extract the content of the last \\boxed{...} in a string.

    Handles nested braces inside the box.

    Returns:
        - The content inside the last \\boxed{...}
        - None if no boxed expression is found
    """

    marker = r"\boxed{"
    start_positions = []

    # Find all occurrences of "\boxed{"
    idx = 0
    while True:
        idx = text.find(marker, idx)
        if idx == -1:
            break
        start_positions.append(idx)
        idx += len(marker)

    if not start_positions:
        return None

    # Take the last occurrence
    start = start_positions[-1] + len(marker)

    brace_count = 1
    i = start

    while i < len(text) and brace_count > 0:
        if text[i] == "{":
            brace_count += 1
        elif text[i] == "}":
            brace_count -= 1
        i += 1

    if brace_count != 0:
        # Unbalanced braces
        return None

    # Extract content excluding the final closing brace
    return text[start : i - 1].strip()


def normalize_answer(ans: str) -> str | None:
    """
    Normalize numeric answers for fair comparison.

    - Remove commas
    - Strip spaces
    - Convert to float if possible
    - Remove trailing .0
    """

    if ans is None:
        return None

    ans = ans.strip()
    ans = ans.replace(",", "")

    # Remove surrounding LaTeX if present
    ans = ans.replace("$", "")

    # Remove whitespace
    ans = re.sub(r"\s+", "", ans)

    # Try numeric normalization
    try:
        num = float(ans)
        if num.is_integer():
            return str(int(num))
        return str(num)
    except:
        return ans


def compute_accuracy(
    responses: list[str],
    dataset,
):
    """
    Compute exact match accuracy between:
    - Model boxed outputs
    - GSM8K ground truth answers
    """

    correct = 0
    total = len(responses)

    predictions = []
    references = []

    for response, example in zip(responses, dataset):

        # Extract model prediction
        pred = extract_last_boxed(response)
        pred = normalize_answer(pred)

        # Extract ground truth
        gold = example["y_true"].strip()
        gold = normalize_answer(gold).strip()

        predictions.append(pred)
        references.append(gold)

        if pred is not None and pred == gold:
            correct += 1

    accuracy = correct / total if total > 0 else 0.0

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "predictions": predictions,
        "references": references,
    }


MATH_PROMPT = """
Solve the following math word problem carefully.

Think step by step to ensure the reasoning is correct.
When you are confident in the final answer, output ONLY:

\\boxed{{FINAL_ANSWER}}

Do not include any additional text in the box.

Problem:
{question}
""".strip()
