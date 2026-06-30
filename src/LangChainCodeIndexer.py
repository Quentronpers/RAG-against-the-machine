# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   LangChainCodeIndexer.py                              :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/12 11:43:59 by qdecross            #+#    #+#            #
#   Updated: 2026/06/30 07:26:19 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import pickle
import logging
import os
from tqdm import tqdm
from .tools import custom_preprocess
from typing import Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_community.retrievers import BM25Retriever


class LangChainCodeIndexer:
    """
    End-to-end code repository indexing using LangChain and BM25.

    Provides a complete pipeline to load code files with language-aware
    parsing, split them into semantically meaningful chunks, build a BM25
    full-text index, and persist it to disk for later retrieval.
    """
    def __init__(self, repo_path: str,
                 save_dir: str,
                 max_chunk_size: int = 2000) -> None:
        """
        Initialize the indexer with repository and output paths.

        Args:
            repo_path: Root directory path of the code repository to index.
            save_dir: Directory where the index and chunks will be saved.
            max_chunk_size: Maximum character length for document chunks
                (default: 2000).
        """
        self.repo_path: str = repo_path
        self.save_dir: str = save_dir
        self.max_chunk_size: int = max_chunk_size
        self.retriever: Optional[BM25Retriever] = None

    def ingest_repository(self) -> None:
        """
        Execute the complete ingestion pipeline: load, chunk, index, and save.

        Orchestrates all steps of the indexing process from document loading
        through final persistence to disk.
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
        Load documents from the repository with language-specific parsing.

        Filters files by allowed extensions (.py, .md, .txt) and applies
        LangChain's language-specific parsers for accurate content extraction.

        Returns:
            A list of LangChain Document objects with text
            content and metadata.
        """
        allowed_extensions = {".py", ".md", ".txt"}
        documents: list[Document] = []
        lang_map = {
            ".py": Language.PYTHON,
            ".md": Language.MARKDOWN
        }

        valid_file_paths = []
        for root, _, files in os.walk(self.repo_path):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in allowed_extensions:
                    valid_file_paths.append(os.path.join(root, file))

        for file_path in tqdm(valid_file_paths, desc="Loading files",
                              unit="file"):
            ext = os.path.splitext(file_path)[1].lower()
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                language = lang_map.get(ext, "Unknown")

                doc = Document(
                    page_content=content,
                    metadata={"source": file_path, "language": language}
                )
                documents.append(doc)
            except UnicodeDecodeError:
                pass
            except OSError as e:
                logging.debug(f"Skipped {file_path} due to OS error: {e}")

        return documents

    def _chunk_documents(self, documents: list[Document],
                         max_chunk_size: int = 2000) -> list[Document]:
        """
        Split documents into semantically meaningful chunks.

        Uses language-aware RecursiveCharacterTextSplitter when possible,
        falling back to generic splitting for unknown languages. Preserves
        character index metadata for later source attribution.

        Args:
            documents: List of raw Document objects to chunk.
            max_chunk_size: Maximum character length per chunk (default: 2000).

        Returns:
            A list of chunked Document objects with start/end indices.
        """
        chunks: list[Document] = []

        generic_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_size,
            chunk_overlap=int(max_chunk_size*0.2),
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
                        chunk_overlap=int(max_chunk_size*0.2),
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
                filename = os.path.basename(raw_path)
                chunk.page_content = (f"File: {filename} Path: {raw_path}"
                                      f"\n\n{chunk.page_content}")

                chunks.append(chunk)

        return chunks

    def _build_and_save_bm25(self, chunks: list[Document]) -> None:
        """
        Build BM25 index from chunks and persist to disk.

        Creates a BM25Retriever with custom preprocessing and saves both
        the index and raw chunks to separate pickle files for later loading.

        Args:
            chunks: List of chunked Document objects to index.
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

        except OSError as e:
            logging.error(f"Failed to write files or create directories: {e}")
        except pickle.PicklingError as e:
            logging.error(f"Failed to serialize index or chunks: {e}")
        except ValueError as e:
            logging.error("Invalid parameters provided to BM25 "
                          f"or pickle: {e}")
