# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   models.py                                            :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/17 09:40:07 by qdecross            #+#    #+#            #
#   Updated: 2026/06/30 10:47:07 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from typing import Union, Sequence
import uuid
from pydantic import BaseModel, Field


class InternalSearchResult(BaseModel):
    """Internal representation of a single search result with text
    span metadata."""
    file_path: str
    first_character_index: int
    last_character_index: int
    snippet: str


class MinimalSource(BaseModel):
    """
    Minimal representation of a source document location.

    Contains file path and character index bounds for a retrieved text span
    from the knowledge base.
    """
    file_path: str
    first_character_index: int
    last_character_index: int


class MinimalSearchResults(BaseModel):
    """
    Search results for a single question with retrieved sources.

    Generates a random UUID for question_id if not provided to ensure
    unique identification across datasets.
    """
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question_str: str = Field(..., alias="question")
    retrieved_sources: list[MinimalSource]

    class Config:
        populate_by_name = True


class StudentSearchResults(BaseModel):
    """
    Final structured output containing search results and metadata.

    Wraps multiple MinimalSearchResults objects along with the requested
    k parameter for result count tracking.
    """
    search_results: Sequence[MinimalSearchResults]
    k: int


class MinimalAnswer(MinimalSearchResults):
    """
    Search results extended with a generated natural language answer.

    Extends MinimalSearchResults to include the LLM-generated response
    to the user's question.
    """
    answer: str


class StudentSearchResultsAndAnswer(StudentSearchResults):
    """
    Final output combining search results with their corresponding answers.

    Wraps multiple MinimalAnswer objects containing both retrieved sources
    and LLM-generated answers for each question.
    """
    search_results: Sequence[MinimalAnswer]


class UnansweredQuestion(BaseModel):
    """Question without an answer yet (for dataset input)."""
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question_str: str = Field(..., alias="question")

    class Config:
        populate_by_name = True


class AnsweredQuestion(UnansweredQuestion):
    """
    Question with ground-truth sources and answer annotations.

    Used for evaluation purposes to compare against system-generated results.
    """
    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """
    Dataset container for RAG evaluation questions.

    Holds a collection of both answered and unanswered questions for
    processing through the RAG pipeline.
    """
    rag_questions: list[Union[AnsweredQuestion, UnansweredQuestion]]
