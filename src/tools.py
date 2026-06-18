# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   tools.py                                             :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/18 08:54:57 by qdecross            #+#    #+#            #
#   Updated: 2026/06/18 09:01:54 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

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
