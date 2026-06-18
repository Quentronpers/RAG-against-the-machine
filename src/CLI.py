# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   CLI.py                                               :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/17 09:50:13 by qdecross            #+#    #+#            #
#   Updated: 2026/06/17 13:22:18 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import os
from tqdm import tqdm
from .LangChainCodeIndexer import LangChainCodeIndexer
from .RetrievalSystem import RetrievalSystem
from .AnswerGenerator import AnswerGenerator
from .models import MinimalSource, MinimalSearchResults, StudentSearchResults
from .models import MinimalAnswer, StudentSearchResultsAndAnswer, RagDataset


class RAGCLI:
    """
    Command-line interface for the RAG against the machine project.
    """

    def __init__(self) -> None:
        """
        Initialize default paths for the repository and the index.
        These paths should match your project structure.
        """
        self.repo_path = "vllm-0.10.1"
        self.index_path = "data/index/db_indexs"

    def index(self, max_chunk_size: int = 2000) -> None:
        """
        Index the given repository into a BM25 searchable format.

        Args:
            max_chunk_size (int): The maximum character length for chunks.
        """
        print(f"Starting indexing with max_chunk_size={max_chunk_size}...")
        indexer = LangChainCodeIndexer(self.repo_path,
                                       self.index_path,
                                       max_chunk_size)
        indexer.ingest_repository()

    def search(self, query: str, k: int = 5) -> None:
        """
        Search for the most relevant code snippets in the indexed knowledge
        base. Includes a temporary print control for development.

        Args:
            query (str): The question to search for in the codebase.
            k (int): Number of snippets to retrieve.
        """
        retriever = RetrievalSystem(self.index_path)

        raw_results = retriever.search(query, k=k)

        sources: list[MinimalSource] = []
        for res in raw_results:
            sources.append(
                MinimalSource(
                    file_path=res.file_path,
                    first_character_index=res.first_character_index,
                    last_character_index=res.last_character_index
                )
            )

        single_result = MinimalSearchResults(
            question=query,
            retrieved_sources=sources
        )

        final_output = StudentSearchResults(
            search_results=[single_result],
            k=k
        )

        print(final_output.model_dump_json(indent=2))

    def answer(self, query: str, k: int = 5) -> None:
        """
        Retrieve context for a query and generate an LLM answer.
        Outputs a strict JSON format.

        Args:
            query (str): The question to answer.
            k (int): Number of snippets to retrieve for context.
        """
        retriever = RetrievalSystem(self.index_path)
        raw_results = retriever.search(query, k=k)

        sources: list[MinimalSource] = []
        snippets_for_llm: list[str] = []

        for res in raw_results:
            sources.append(
                MinimalSource(
                    file_path=res.file_path,
                    first_character_index=res.first_character_index,
                    last_character_index=res.last_character_index
                )
            )
            snippets_for_llm.append(res.snippet)

        generator = AnswerGenerator()
        final_answer_text = generator.generate_answer(query, snippets_for_llm)

        single_result = MinimalAnswer(
            question=query,
            retrieved_sources=sources,
            answer=final_answer_text
        )

        final_output = StudentSearchResultsAndAnswer(
            search_results=[single_result],
            k=k
        )

        print(final_output.model_dump_json(indent=2))

    def search_dataset(self, dataset_path: str,
                       k: int = 5,
                       save_directory: str = "data/output/search_results"
                       ) -> None:
        """
        Process multiple questions from a dataset and output search results
        to a file.
        """
        try:
            with open(dataset_path, "r", encoding="utf-8") as f:
                dataset = RagDataset.model_validate_json(f.read())
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return

        retriever = RetrievalSystem(self.index_path)
        all_search_results: list[MinimalSearchResults] = []

        print(f"Processing {len(dataset.rag_questions)} "
              f"questions from {dataset_path}...")

        for item in tqdm(dataset.rag_questions, desc="Searching context",
                         unit="q"):
            raw_results = retriever.search(item.question, k=k)

            sources: list[MinimalSource] = []
            for res in raw_results:
                sources.append(
                    MinimalSource(
                        file_path=res.file_path,
                        first_character_index=res.first_character_index,
                        last_character_index=res.last_character_index
                    )
                )

            single_result = MinimalSearchResults(
                question_id=item.question_id,
                question=item.question,
                retrieved_sources=sources
            )
            all_search_results.append(single_result)

        final_output = StudentSearchResults(
            search_results=all_search_results,
            k=k
        )

        os.makedirs(save_directory, exist_ok=True)
        filename = os.path.basename(dataset_path)
        save_path = os.path.join(save_directory, filename)

        with open(save_path, "w", encoding="utf-8") as f:
            f.write(final_output.model_dump_json(indent=2))

        print(f"Saved student_search_results to {save_path}")
