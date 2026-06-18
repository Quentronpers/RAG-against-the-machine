# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   tools.py                                             :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/18 08:54:57 by qdecross            #+#    #+#            #
#   Updated: 2026/06/18 14:04:36 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import re

# Extended list of stop words to completely clean the queries and the index
STOP_WORDS = {
    "how", "to", "what", "is", "a", "the", "in", "of", "and", "for", "do",
    "can", "does", "are", "when", "using", "from", "on", "you", "my", "i",
    "it", "with", "as", "at", "by", "this", "that", "which", "or", "be",
    "an", "between", "method"
}


def custom_preprocess(text: str) -> list[str]:
    """
    Cleans the input text by removing punctuation, converting to lowercase,
    and filtering out common stop words to optimize BM25 scoring.

    Args:
        text (str): The raw text or query to preprocess.

    Returns:
        list[str]: A list of significant tokens for the search index.
    """
    clean_text = re.sub(r'[^a-zA-Z0-9\s_]', ' ', text.lower())
    return [word for word in clean_text.split() if word not in STOP_WORDS]


def check_overlap(retrieved_start: int,
                  retrieved_end: int,
                  expected_start: int,
                  expected_end: int) -> bool:
    """
    Checks if the Intersection over Union (IoU) exceeds 5%.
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
