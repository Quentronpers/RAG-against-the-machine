# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   tools.py                                             :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/18 08:54:57 by qdecross            #+#    #+#            #
#   Updated: 2026/06/26 11:31:26 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import re

# Extended list of stop words to completely clean the queries and the index
STOP_WORDS = {
    "how", "to", "what", "is", "a", "the", "in", "of", "and", "for", "do",
    "can", "does", "are", "when", "using", "from", "on", "you", "my", "i",
    "it", "with", "as", "at", "by", "this", "that", "which", "or", "be",
    "an", "between", "method", "def", "class", "return", "self", "import"
}


def custom_preprocess(text: str) -> list[str]:
    """
    Clean and preprocess input text for BM25 indexing.

    Removes punctuation, converts to lowercase, and filters out common
    stop words to optimize BM25 scoring and search relevance.

    Args:
        text: The raw text or query to preprocess.

    Returns:
        A list of significant tokens for the search index.
    """
    tokens = []

    spaced_text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    raw_words = re.findall(r'[a-zA-Z0-9_]+', spaced_text)
    for word in raw_words:
        word_lower = word.lower()
        if word_lower in STOP_WORDS or len(word_lower) < 2:
            continue

        tokens.append(word_lower)

        if '_' in word_lower:
            sub_parts = word_lower.split('_')
            tokens.extend([p for p in sub_parts if p
                           not in STOP_WORDS and len(p) > 1])

    return tokens


def check_overlap(retrieved_start: int,
                  retrieved_end: int,
                  expected_start: int,
                  expected_end: int) -> bool:
    """
    Calculate Intersection over Union (IoU) between two text spans.

    Determines if the overlap between retrieved and expected character
    ranges exceeds the 5% threshold.

    Args:
        retrieved_start: The starting character index of the retrieved span.
        retrieved_end: The ending character index of the retrieved span.
        expected_start: The starting character index of the expected span.
        expected_end: The ending character index of the expected span.

    Returns:
        True if IoU exceeds 5%, False otherwise.
    """
    overlap_start = max(retrieved_start, expected_start)
    overlap_end = min(retrieved_end, expected_end)
    intersection = max(0, overlap_end - overlap_start)

    retrieved_length = max(0, retrieved_end - retrieved_start)
    expected_length = max(0, expected_end - expected_start)

    union = retrieved_length + expected_length - intersection

    if union == 0:
        return False

    iou = intersection / union
    return iou > 0.05
