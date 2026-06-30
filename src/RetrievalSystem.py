# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   RetrievalSystem.py                                   :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/16 14:53:14 by qdecross            #+#    #+#            #
#   Updated: 2026/06/30 07:21:28 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import pickle
import logging
from typing import Optional
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from .models import InternalSearchResult


class RetrievalSystem:
    """
    BM25-based retrieval system for fetching relevant code snippets.

    Loads and manages a pre-built BM25 index to retrieve the most
    relevant document chunks matching user queries.
    """

    def __init__(self, index_path: str):
        """
        Load a pre-built BM25 index from disk.

        Args:
            index_path: Path to the pickled BM25 index file.

        Raises:
            FileNotFoundError: If the index file does not exist.
            pickle.UnpicklingError: If the index file is corrupted.
            EOFError: If the index file is empty.
        """
        self.dbindex: Optional[BM25Retriever] = None

        try:
            with open(index_path, "rb") as f:
                self.dbindex = pickle.load(f)
            logging.info(f"Successfully loaded index from {index_path}")
        except FileNotFoundError:
            logging.error(f"Index file not found at {index_path}. "
                          "Please run indexing first.")
        except pickle.UnpicklingError as e:
            logging.error(f"Corrupted index file (failed to unpickle): {e}")
        except EOFError:
            logging.error("Index file is empty.")

    def search(self, query: str, k: int = 5) -> list[InternalSearchResult]:
        """
        Retrieve the top-k most relevant document chunks for a query.

        Args:
            query: The search query or user question.
            k: Number of results to return (default: 5).

        Returns:
            A list of InternalSearchResult objects containing file path,
            character indices, and snippet content for each match.
        """
        if self.dbindex is None:
            logging.error("Cannot perform search: Index is not loaded.")
            return []

        self.dbindex.k = k

        try:
            retrieved_docs: list[Document] = self.dbindex.\
                invoke(query)[:k]

            results: list[InternalSearchResult] = []

            for doc in retrieved_docs:
                result_entry = InternalSearchResult(
                    file_path=str(doc.metadata.get("file_path", "Unknown")),
                    first_character_index=int(doc.metadata
                                              .get("first_character_index",
                                                   0) or 0),
                    last_character_index=int(doc.metadata
                                             .get("last_character_index",
                                                  0)),
                    snippet=str(doc.page_content)
                )
                results.append(result_entry)

            return results

        except ValueError as e:
            logging.error(f"ValueError during search (e.g., empty query): {e}")
            return []
        except AttributeError as e:
            logging.error(f"AttributeError (Corrupted index metadata): {e}")
            return []
