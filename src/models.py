# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   models.py                                            :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/17 09:40:07 by qdecross            #+#    #+#            #
#   Updated: 2026/06/17 10:19:19 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import uuid
from pydantic import BaseModel, Field


class InternalSearchResult(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int
    snippet: str


class MinimalSource(BaseModel):
    """
    Represents a minimal source of information retrieved from
    the knowledge base.
    """
    file_path: str
    first_character_index: int
    last_character_index: int


class MinimalSearchResults(BaseModel):
    """
    Represents the search results for a single question.
    Generates a random UUID if no question_id is provided.
    """
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str
    retrieved_sources: list[MinimalSource]


class StudentSearchResults(BaseModel):
    """
    Represents the final structured output containing all search results
    and the requested 'k' parameter.
    """
    search_results: list[MinimalSearchResults]
    k: int


class MinimalAnswer(MinimalSearchResults):
    """
    Extends MinimalSearchResults to include the
    generated natural language answer.
    """
    answer: str


class StudentSearchResultsAndAnswer(StudentSearchResults):
    """
    Represents the final structured output containing search results
    and their generated answers.
    """
    search_results: list[MinimalAnswer]
