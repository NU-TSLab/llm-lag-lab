def estimate_comprehension(vocab_difficulty, sentence_difficulty, specialized_difficulty=0.0):
    if (
        vocab_difficulty < 2.0
        and sentence_difficulty < 2.0
        and specialized_difficulty <= 1.0
    ):
        return "低"

    if (
        vocab_difficulty >= 3.0
        or sentence_difficulty >= 2.3
        or specialized_difficulty >= 2.0
    ):
        return "高"

    return "中"
