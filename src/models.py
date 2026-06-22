# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   models.py                                            :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/17 09:40:07 by qdecross            #+#    #+#            #
#   Updated: 2026/06/22 10:13:50 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from typing import Union, Sequence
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
    question_str: str
    retrieved_sources: list[MinimalSource]


class StudentSearchResults(BaseModel):
    """
    Represents the final structured output containing all search results
    and the requested 'k' parameter.
    """
    search_results: Sequence[MinimalSearchResults]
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
    search_results: Sequence[MinimalAnswer]


class UnansweredQuestion(BaseModel):
    """
    Represents a question without an answer yet.
    """
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """
    Represents a question that already has sources and an answer.
    """
    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """
    Represents a dataset of RAG questions (answered or unanswered).
    """
    rag_questions: list[Union[AnsweredQuestion, UnansweredQuestion]]
