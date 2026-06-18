# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   RetrievalSystem.py                                   :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/16 14:53:14 by qdecross            #+#    #+#            #
#   Updated: 2026/06/18 10:23:46 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import pickle
import logging
import string
from typing import Optional
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from .models import InternalSearchResult


class RetrievalSystem:
    """
    Système de recherche pour récupérer les snippets pertinents
    à partir de l'index BM25 sauvegardé.
    """

    def __init__(self, index_path: str):
        """
        Charge l'index BM25 depuis le disque.
        """
        self.dbindex: Optional[BM25Retriever] = None

        try:
            with open(index_path, "rb") as f:
                self.dbindex = pickle.load(f)
            logging.info(f"Successfully loaded index from {index_path}")
        except FileNotFoundError:
            logging.error(f"Index file not found at {index_path}")
        except Exception as e:
            logging.error(f"Failed to load the index: {e}")

    def search(self, query: str, k: int = 5) -> list[InternalSearchResult]:
        """
        Recherche les k fragments les plus pertinents pour une requête donnée.

        Args:
            query (str): La question de l'utilisateur.
            k (int): Nombre de résultats à retourner.

        Returns:
            list[dict]: Liste de dictionnaires contenant le chemin du fichier,
                        les indices (first/last character) et le contenu.
        """
        if self.dbindex is None:
            logging.error("Cannot perform search: Index is not loaded.")
            return []

        self.dbindex.k = k

        stop_words = {"how", "to", "what", "is", "a", "the",
                      "in", "of", "and", "for", "do", "can"}

        clean_query = query.lower().translate(
            str.maketrans('', '', string.punctuation))
        filtered_words = [word for word in clean_query.split()
                          if word not in stop_words]
        optimized_query = " ".join(filtered_words)

        try:
            retrieved_docs: list[Document] = self.dbindex.\
                invoke(optimized_query)

            results: list[InternalSearchResult] = []

            for doc in retrieved_docs:
                result_entry = InternalSearchResult(
                    file_path=str(doc.metadata.get("file_path", "Unknown")),
                    first_character_index=int(doc.metadata
                                              .get("first_character_index",
                                                   0)),
                    last_character_index=int(doc.metadata
                                             .get("last_character_index",
                                                  0)),
                    snippet=str(doc.page_content)
                )
                results.append(result_entry)

            return results

        except Exception as e:
            logging.error(f"An error occurred during the search: {e}")
            return []
