# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   LangChainCodeIndexer.py                              :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/12 11:43:59 by qdecross            #+#    #+#            #
#   Updated: 2026/06/16 13:48:33 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import pickle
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
    def __init__(self, repo_path: str, index_save_path: str):
        """
        Initializes the indexer with repository and index paths.

        Args:
            repo_path (str): The root directory path of the code repository.
            index_save_path (str): The file path where the BM25 index (pickle)
            will be saved.
        """
        self.repo_path = repo_path
        self.index_save_path = index_save_path
        self.retriever = None

    def ingest_repository(self):
        """
        Executes the full ingestion pipeline: load, chunk, index, and save.
        """
        print("1. Loading documents...")
        documents: list[Document] = self._load_documents()

        print("2. Content chunking...")
        chunks = self._chunk_documents(documents)

        print("3. Creation of the BM25 index...")
        self._build_and_save_bm25(chunks)

        print("== Ingestion finalised ==")

    def _load_documents(self):
        """
        Loads documents from the repository,
        applying language-specific parsers.

        Returns:
            list: A list of LangChain Document
            objects containing text and metadata.
        """
        allowed_extensions = [
            ".py", ".sh", ".json", ".md", ".env", ".toml", ".yml", ".yaml",
            ".js", ".cmake", ".hpp", ".cu", ".h", ".cuh", ".cpp", ".inl",
            "dockerfile", ".html", ".css", ".jinja", ".patch", ".txt"
            ]

        loader = GenericLoader.from_filesystem(
            path=self.repo_path,
            show_progress=True,
            glob="**/*",
            suffixes=allowed_extensions,
            parser=LanguageParser()
        )
        documents = loader.load()

        print(f"Loading complet : {len(documents)} valid files found.")

        return documents

    def _chunk_documents(self, documents: list[Document]) -> list:
        """
        Splits the loaded documents into smaller chunks based on syntax.

        Args:
            documents (list): The list of raw Document objects.

        Returns:
            list: A list of chunked Document objects.
        """
        chunks = []
        generic_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=150
        )
        for doc in documents:
            language = doc.metadata.get("language", "Unknown")
            if language != "Unknown":
                try:
                    splitter = RecursiveCharacterTextSplitter.\
                        from_language(language)
                    chunk = splitter.split_documents([doc])
                    chunks.extend(chunk)
                except ValueError:
                    chunk = generic_splitter.split_documents([doc])
                    chunks.extend(chunk)
            else:
                chunk = generic_splitter.split_documents([doc])
                chunks.extend(chunk)
        return chunks

    def _build_and_save_bm25(self, chunks: list):
        """
        Builds the BM25 retriever from the chunked documents
        and saves it to disk.

        Args:
            chunks (list): The list of chunked Document objects.
        """
        self.retriever = BM25Retriever.from_documents(chunks)
        with open(self.index_save_path, "wb") as f:
            pickle.dump(self.retriever, f)

