# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   LangChainCodeIndexer.py                              :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/12 11:43:59 by qdecross            #+#    #+#            #
#   Updated: 2026/06/22 11:47:25 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import pickle
import logging
import os
from tqdm import tqdm
from .tools import custom_preprocess
from typing import Optional
from langchain_core.documents import Document
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever


class LangChainCodeIndexer:
    """
    Handles the ingestion and retrieval of a code repository using
    LangChain and BM25.

    This class provides a pipeline to load code files, split them using
    language-aware chunking, build a BM25 index in memory,
    and persist it to disk.
    """
    def __init__(self, repo_path: str,
                 save_dir: str,
                 max_chunk_size: int = 2000) -> None:
        """
        Initializes the indexer with repository and index paths.

        Args:
            repo_path (str): The root directory path of the code repository.
            index_save_path (str): The file path where the BM25 index (pickle)
            will be saved.
        """
        self.repo_path: str = repo_path
        self.save_dir: str = save_dir
        self.max_chunk_size: int = max_chunk_size
        self.retriever: Optional[BM25Retriever] = None

    def ingest_repository(self) -> None:
        """
        Executes the full ingestion pipeline: load, chunk, index, and save.
        """
        print("1. Loading documents...")
        documents: list[Document] = self._load_documents()

        print("2. Content chunking...")
        chunks: list[Document] = self._chunk_documents(documents,
                                                       self.max_chunk_size)

        print("3. Creation of the BM25 index...")
        self._build_and_save_bm25(chunks)

        print("== Ingestion finalised ==")

    def _load_documents(self) -> list[Document]:
        """
        Loads documents from the repository,
        applying language-specific parsers.

        Returns:
            list: A list of LangChain Document
            objects containing text and metadata.
        """
        allowed_extensions = [
            ".py", ".md", ".txt"
            ]

        try:
            loader = GenericLoader.from_filesystem(
                path=self.repo_path,
                show_progress=True,
                glob="**/*",
                suffixes=allowed_extensions,
                parser=LanguageParser()
            )
            documents: list[Document] = loader.load()
            print(f"Loading complet : {len(documents)} valid files found.")
            return documents
        except Exception as e:
            logging.error(f"Failed to load documents: {e}")
            return []

    def _chunk_documents(self, documents: list[Document],
                         max_chunk_size: int = 2000) -> list[Document]:
        """
        Splits the loaded documents into smaller chunks based on syntax.

        Args:
            documents (list): The list of raw Document objects.

        Returns:
            list: A list of chunked Document objects.
        """
        chunks: list[Document] = []

        generic_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_size,
            chunk_overlap=150,
            add_start_index=True
        )

        for doc in tqdm(documents, unit="file"):
            language = doc.metadata.get("language", "Unknown")
            current_chunks = []

            if language != "Unknown":
                try:
                    splitter = RecursiveCharacterTextSplitter.from_language(
                        language=language,
                        chunk_size=max_chunk_size,
                        chunk_overlap=150,
                        add_start_index=True
                    )
                    current_chunks = splitter.split_documents([doc])
                except ValueError:
                    current_chunks = generic_splitter.split_documents([doc])
            else:
                current_chunks = generic_splitter.split_documents([doc])

            for chunk in current_chunks:
                start_idx = chunk.metadata.get("start_index", 0)

                chunk.metadata["first_character_index"] = \
                    start_idx
                chunk.metadata["last_character_index"] = \
                    start_idx + len(chunk.page_content)
                raw_path = chunk.metadata.get("source", "Unknown")
                chunk.metadata["file_path"] = raw_path

                chunks.append(chunk)

        return chunks

    def _build_and_save_bm25(self, chunks: list[Document]) -> None:
        """
        Builds the BM25 retriever from the chunked documents
        and saves it to disk.

        Args:
            chunks (list): The list of chunked Document objects.
        """
        if not chunks:
            logging.warning("No chunks provided to build the index.")
            return

        index_dir = os.path.join(self.save_dir, "bm25_index")
        chunks_dir = os.path.join(self.save_dir, "chunks")
        os.makedirs(index_dir, exist_ok=True)
        os.makedirs(chunks_dir, exist_ok=True)

        try:
            chunks_path = os.path.join(chunks_dir, "chunks.pkl")
            with open(chunks_path, "wb") as f:
                pickle.dump(chunks, f)
            logging.info(f"Successfully saved {len(chunks)} "
                         f"chunks to {chunks_path}")

            self.retriever = BM25Retriever.from_documents(
                chunks,
                preprocess_func=custom_preprocess
            )
            index_path = os.path.join(index_dir, "index.pkl")
            with open(index_path, "wb") as f:
                pickle.dump(self.retriever, f)
            logging.info(f"Successfully saved BM25 index to {index_path}")

        except IOError as e:
            logging.error(f"Failed to write files to disk: {e}")
        except Exception as e:
            logging.error(f"Unexpected error during saving: {e}")
