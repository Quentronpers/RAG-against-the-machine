# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   CLI.py                                               :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/17 09:50:13 by qdecross            #+#    #+#            #
#   Updated: 2026/06/22 09:29:08 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import os
from pydantic import ValidationError
from tqdm import tqdm
from .tools import check_overlap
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
        self.repo_path = "data/raw/vllm-0.10.1"
        self.processed_data_dir = "data/processed/"
        self.index_file_path = os.path.join(self.processed_data_dir,
                                            "bm25_index",
                                            "index.pkl")

    def index(self, max_chunk_size: int = 2000) -> None:
        """
        Index the given repository into a BM25 searchable format.

        Args:
            max_chunk_size (int): The maximum character length for chunks.
        """
        print(f"Starting indexing with max_chunk_size={max_chunk_size}...")
        indexer = LangChainCodeIndexer(self.repo_path,
                                       self.processed_data_dir,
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
        retriever = RetrievalSystem(self.index_file_path)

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
            question_str=query,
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

        single_result = MinimalAnswer(
            question_str=query,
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
                question_str=item.question,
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

    def answer_dataset(self,
                       student_search_results_path: str,
                       save_directory: str =
                       "data/output/search_results_and_answer") -> None:
        """
        Read search results, reconstruct text context from file indices,
        and generate LLM answers for the entire dataset.

        Args:
            student_search_results_path (str): Path to the JSON
            containing search results.
            save_directory (str): Directory to save the final answers JSON.
        """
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

            single_answer = MinimalAnswer(
                question_id=item.question_id,
                question_str=item.question_str,
                retrieved_sources=item.retrieved_sources,
                answer=final_answer_text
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
        Evaluate search results against ground truth
        annotations using Recall@k.

        Args:
            student_answer_path (str): Path to the generated search
            results JSON.
            dataset_path (str): Path to the ground truth
            AnsweredQuestions JSON.
            k (int): The k value to evaluate up to.
            max_context_length (int): Maximum chunk size used.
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

                # ==========================================
                # --- LE MOUCHARD DE DEBUG À AJOUTER ICI ---
                # ==========================================
                if current_k == 5 and question_score == 0:
                    print("\n❌ ÉCHEC TOTAL SUR LA QUESTION : "
                          f"'{student_res.question_str}'")

                    print("\n🎯 CE QUE LA MOULINETTE ATTENDAIT :")
                    for exp in expected_sources:
                        print(f"  -> {exp.file_path} (Index: "
                              f"{exp.first_character_index} à "
                              f"{exp.last_character_index})")

                    print("\n🤡 CE QUE BM25 A PROPOSÉ (Top 5) :")
                    for ret in top_k_retrieved:
                        print(f"  -> {ret.file_path} (Index: "
                              f"{ret.first_character_index} à "
                              f"{ret.last_character_index})")
                    print("-" * 60)
                # ==========================================

            recall_at_k = total_score / len(student_data.search_results)

            formatted_k = f"{current_k:02d}"
            print(f"Recall@{formatted_k}: {recall_at_k:.3f}")
