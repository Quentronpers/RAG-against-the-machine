# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   CLI.py                                               :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/17 09:50:13 by qdecross            #+#    #+#            #
#   Updated: 2026/07/06 09:13:44 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import os
import sys
from pydantic import ValidationError
from tqdm import tqdm
from .tools import check_overlap
from .models import MinimalSource, MinimalSearchResults, StudentSearchResults
from .models import MinimalAnswer, StudentSearchResultsAndAnswer, RagDataset


class RAGCLI:
    """
    Command-line interface for the RAG (Retrieval-Augmented Generation) system.

    Provides CLI methods for indexing code repositories, searching for relevant
    snippets, generating LLM answers, and evaluating system performance.
    """

    def __init__(self) -> None:
        """
        Initialize default paths for repository and index locations.

        Sets up project-specific paths that should be adjusted to match
        your actual directory structure.
        """
        self.repo_path = "data/raw/vllm-0.10.1"
        self.processed_data_dir = "data/processed/"
        self.index_file_path = os.path.join(self.processed_data_dir,
                                            "bm25_index",
                                            "index.pkl")

    def index(self, max_chunk_size: int = 2000) -> None:
        """
        Index a code repository into a searchable BM25 format.

        Args:
            max_chunk_size: Maximum character length for document chunks
                (default: 2000).
        """
        from .LangChainCodeIndexer import LangChainCodeIndexer

        if not isinstance(max_chunk_size, int):
            print("Error: max_chunk_size must be an integer, "
                  f"got {type(max_chunk_size).__name__}", file=sys.stderr)
            sys.exit(1)
        if max_chunk_size <= 10 or max_chunk_size > 2000:
            print("Error: max_chunk_size must be > than 10 and <= 2000, "
                  f"got {max_chunk_size}", file=sys.stderr)
            sys.exit(1)

        print(f"Starting indexing with max_chunk_size={max_chunk_size}...")
        indexer = LangChainCodeIndexer(self.repo_path,
                                       self.processed_data_dir,
                                       max_chunk_size)
        indexer.ingest_repository()

    def search(self, query: str, k: int = 5) -> None:
        """
        Search for the most relevant code snippets in the
        indexed knowledge base.

        Retrieves the top-k matching documents and outputs
        results in JSON format.

        Args:
            query: The search question or natural language query.
            k: Number of snippets to retrieve (default: 5).
        """
        from .RetrievalSystem import RetrievalSystem
        with tqdm(total=3, desc="🔍 Search process",
                  unit="step",
                  file=sys.stderr) as pbar:

            pbar.set_postfix_str("Loading BM25 index...")
            retriever = RetrievalSystem(self.index_file_path)
            pbar.update(1)

            pbar.set_postfix_str("Running retrieval...")
            raw_results = retriever.search(query, k=k)
            pbar.update(1)

            pbar.set_postfix_str("Formatting output...")
            sources = []
            for res in raw_results:
                sources.append(
                    MinimalSource(
                        file_path=res.file_path,
                        first_character_index=res.first_character_index,
                        last_character_index=res.last_character_index
                    )
                )

            single_result = MinimalSearchResults.model_validate(
                {"question": query, "retrieved_sources": sources}
            )

            final_output = StudentSearchResults(
                search_results=[single_result],
                k=k
            )
            pbar.update(1)
            pbar.set_postfix_str("Done!")

        print(final_output.model_dump_json(indent=2))

    def answer(self, query: str, k: int = 5) -> None:
        """
        Retrieve context snippets and generate an LLM-based answer.

        Combines BM25 retrieval with an LLM to provide natural language
        answers grounded in the indexed code. Outputs structured JSON.

        Args:
            query: The question to answer.
            k: Number of context snippets to retrieve (default: 5).
        """
        from .AnswerGenerator import AnswerGenerator
        from .RetrievalSystem import RetrievalSystem

        retriever = RetrievalSystem(self.index_file_path)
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

        single_result = MinimalAnswer.model_validate(
              {"question": query,
               "retrieved_sources": sources,
               "answer": final_answer_text}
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
        Process multiple questions from a dataset and save search results.

        Reads questions from a JSON dataset, performs BM25 retrieval for each,
        and outputs structured results to a file.

        Args:
            dataset_path: Path to the input JSON dataset file.
            k: Number of snippets to retrieve per question (default: 5).
            save_directory: Output directory for results (default:
                "data/output/search_results").
        """
        from .RetrievalSystem import RetrievalSystem
        try:
            with open(dataset_path, "r", encoding="utf-8") as f:
                dataset = RagDataset.model_validate_json(f.read())
        except FileNotFoundError:
            print(f"Error: Dataset file not found at {dataset_path}")
            return
        except IOError as e:
            print(f"Error: I/O issue while reading dataset: {e}")
            return
        except ValidationError as e:
            print(f"Error: Schema validation failed for dataset: {e}")
            return
        except ValueError as e:
            print(f"Error: Invalid JSON format: {e}")
            return

        retriever = RetrievalSystem(self.index_file_path)
        all_search_results: list[MinimalSearchResults] = []

        print(f"Processing {len(dataset.rag_questions)} "
              f"questions from {dataset_path}...")

        for item in tqdm(dataset.rag_questions, desc="Searching context",
                         unit="q"):
            raw_results = retriever.search(item.question_str, k=k)

            sources: list[MinimalSource] = []
            for res in raw_results:
                sources.append(
                    MinimalSource(
                        file_path=res.file_path,
                        first_character_index=res.first_character_index,
                        last_character_index=res.last_character_index
                    )
                )

            single_result = MinimalSearchResults.model_validate(
                {"question_id": item.question_id,
                 "question": item.question_str,
                 "retrieved_sources": sources}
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

    def answer_dataset(self,
                       student_search_results_path: str,
                       save_directory: str =
                       "data/output/search_results_and_answer") -> None:
        """
        Generate LLM answers for an entire dataset of search results.

        Reads pre-computed search results, reconstructs context from file
        indices, and generates answers using an LLM for the complete dataset.

        Args:
            student_search_results_path: Path to JSON file containing search
                results with source metadata.
            save_directory: Output directory for final answers (default:
                "data/output/search_results_and_answer").
        """
        from .AnswerGenerator import AnswerGenerator

        try:
            with open(student_search_results_path, "r", encoding="utf-8") as f:
                search_data = StudentSearchResults.\
                    model_validate_json(f.read())
        except FileNotFoundError:
            print("Error: Search results file not found "
                  f"at {student_search_results_path}")
            return
        except IOError as e:
            print(f"Error: I/O issue while reading search results: {e}")
            return
        except ValidationError as e:
            print(f"Error: Schema validation failed for search results: {e}")
            return
        except ValueError as e:
            print(f"Error: Invalid JSON format: {e}")
            return

        print(f"Loaded {len(search_data.search_results)} questions from "
              f"{student_search_results_path}")

        generator = AnswerGenerator()
        all_answers: list[MinimalAnswer] = []

        for item in tqdm(search_data.search_results,
                         desc="Generating answers",
                         unit="q"):
            context_snippets: list[str] = []

            for source in item.retrieved_sources:
                try:
                    real_file_path = source.file_path
                    with open(real_file_path,
                              "r",
                              encoding="utf-8") as src_file:
                        content = src_file.read()
                        snippet = content[source.first_character_index:source.
                                          last_character_index]
                        context_snippets.append(snippet)
                except FileNotFoundError:
                    print("Warning: File not found for "
                          f"source: {source.file_path}")
                except IOError as e:
                    print("Warning: I/O error while "
                          f"reading {source.file_path}: {e}")
                except UnicodeDecodeError:
                    print("Warning: Encoding error (not UTF-8) "
                          f"in {source.file_path}")

            final_answer_text = generator.generate_answer(item.question_str,
                                                          context_snippets)

            single_answer = MinimalAnswer.model_validate(
                  {"question_id": item.question_id,
                   "question": item.question_str,
                   "retrieved_sources": item.retrieved_sources,
                   "answer": final_answer_text}
            )
            all_answers.append(single_answer)

        final_output = StudentSearchResultsAndAnswer(
            search_results=all_answers,
            k=search_data.k
        )

        os.makedirs(save_directory, exist_ok=True)
        filename = os.path.basename(student_search_results_path)
        save_path = os.path.join(save_directory, filename)

        with open(save_path, "w", encoding="utf-8") as f:
            f.write(final_output.model_dump_json(indent=2))

        print(f"Saved student_search_results_and_answer to {save_path}")

    def evaluate(self, student_answer_path: str,
                 dataset_path: str,
                 k: int = 10,
                 max_context_length: int = 2000) -> None:
        """
        Evaluate search results against ground truth using Recall@k metrics.

        Compares student-generated search results with annotated
        correct sources and computes recall metrics at various k
        values (1, 3, 5, 10).

        Args:
            student_answer_path: Path to JSON file with student search results.
            dataset_path: Path to ground truth JSON dataset with correct
            sources.
            k: Maximum k value for evaluation (default: 10).
            max_context_length: Maximum acceptable chunk size in characters
                (default: 2000).
        """
        try:
            with open(student_answer_path, "r", encoding="utf-8") as f:
                student_data = StudentSearchResults.\
                    model_validate_json(f.read())
        except FileNotFoundError:
            print("Error: Student answer file not found "
                  f"at {student_answer_path}")
            return
        except IOError as e:
            print(f"Error: I/O issue while reading student answers: {e}")
            return
        except ValidationError as e:
            print(f"Error: Schema validation failed for student answers: {e}")
            return
        except ValueError as e:
            print(f"Error: Invalid JSON format: {e}")
            return

        try:
            with open(dataset_path, "r", encoding="utf-8") as f:
                ground_truth = RagDataset.model_validate_json(f.read())
        except FileNotFoundError:
            print(f"Error: Ground truth dataset not found at {dataset_path}")
            return
        except IOError as e:
            print(f"Error: I/O issue while reading ground truth: {e}")
            return
        except ValidationError as e:
            print("Error: Schema validation failed "
                  f"for ground truth dataset: {e}")
            return
        except ValueError as e:
            print(f"Error: Invalid JSON format: {e}")
            return

        truth_dict = {q.question_id: q for q in ground_truth.rag_questions
                      if hasattr(q, 'sources')}

        print("Student data is valid: True")
        print(f"Total number of questions: {len(student_data.search_results)}")
        print(f"Total number of questions with sources: {len(truth_dict)}")
        print("Total number of questions with student sources: "
              f"{len(student_data.search_results)}")
        print("Evaluation Results")
        print(f"Questions evaluated: {len(student_data.search_results)}")

        k_values = [1, 3, 5, 10]

        for current_k in k_values:
            if current_k > k:
                continue

            total_score = 0.0

            for student_res in student_data.search_results:
                q_id = student_res.question_id
                if q_id not in truth_dict:
                    continue

                expected_sources = truth_dict[q_id].sources
                if not expected_sources:
                    continue

                top_k_retrieved = student_res.retrieved_sources[:current_k]

                sources_found = 0

                for exp_src in expected_sources:
                    found = False
                    for ret_src in top_k_retrieved:
                        retrieved_length = ret_src.last_character_index - \
                            ret_src.first_character_index
                        if retrieved_length > max_context_length:
                            continue
                        if exp_src.file_path == ret_src.file_path:
                            if check_overlap(
                                ret_src.first_character_index,
                                ret_src.last_character_index,
                                exp_src.first_character_index,
                                exp_src.last_character_index
                            ):
                                found = True
                                break
                    if found:
                        sources_found += 1

                question_score = sources_found / len(expected_sources)
                total_score += question_score

            recall_at_k = total_score / len(student_data.search_results)

            formatted_k = f"{current_k:02d}"
            print(f"Recall@{formatted_k}: {recall_at_k:.3f}")
