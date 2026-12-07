*This project has been created as part of the 42 curriculum by qdecross.*

# RAG against the machine

## Description
"RAG against the machine" is a Retrieval-Augmented Generation (RAG) system built from scratch to parse, index, and answer questions about the `vLLM` open-source codebase. The goal of this project is to build a fully local, privacy-preserving pipeline that retrieves relevant source code and documentation using a BM25 lexical search, and generates accurate, source-grounded answers using the `Qwen/Qwen3-0.6B` Large Language Model.

## Instructions

### Prerequisites
- Python 3.10
- `uv` package manager

### Installation
Clone the repository, install the dependencies, then download the vLLM 0.10.1 source code that the system indexes (into `data/raw/vllm-0.10.1`):
```bash
make install
make download
```

### Example usage
You can run the different pipeline steps using the CLI interface.

**1. Indexing the knowledge base:**
```bash
uv run python -m src index --max_chunk_size 2000
```

**2. Searching the database (Retrieval):**
```bash
uv run python -m src search "How to configure OpenAI server?" --k 5
```

**3. Answering a single query:**
```bash
uv run python -m src answer "What hardware platforms does vLLM support?" --k 5
```

**4. Full Dataset Evaluation & Answer Generation:**
```bash
uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 10 --save_directory data/output/search_results
uv run python -m src answer_dataset --student_search_results_path data/output/search_results/dataset_docs_public.json --save_directory data/output/search_results_and_answer
uv run python -m src evaluate --student_answer_path data/output/search_results/dataset_docs_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json --k 10 --max_context_length 2000
```

## System Architecture
The system is divided into four strictly typed, object-oriented components:
1. **Ingestion & Indexing (`LangChainCodeIndexer.py`)**: Reads Markdown and Python files from the raw dataset, chunks them safely, and builds a BM25 index.
2. **Retrieval (`RetrievalSystem.py`)**: Loads the serialized BM25 index, preprocesses user queries, and fetches the top-k most relevant chunks using Intersection over Union (IoU) principles for context extraction.
3. **Generation (`AnswerGenerator.py`)**: Wraps the `Qwen/Qwen3-0.6B` model using Hugging Face's `transformers`. It formats the retrieved context into a strict prompt designed to prevent hallucinations.
4. **CLI & Evaluation (`CLI.py`)**: Handles the Pydantic JSON parsing, batch processing (`tqdm`), and evaluation metrics calculation.

## Chunking Strategy
The ingestion pipeline relies on LangChain's `RecursiveCharacterTextSplitter`. To comply with the project guidelines, the maximum chunk size is strictly set to `2000` characters. The metadata for each chunk meticulously preserves the absolute file path and precise character indices (`first_character_index` and `last_character_index`) to ensure perfect alignment during ground-truth evaluation.

## Retrieval Method
The system implements the **BM25** retrieval algorithm. Because chunks are quite large (2000 characters), raw BM25 scoring can be diluted by common English words (stop words). To maximize semantic density, a `custom_preprocess` function is applied during *both* the index building and the querying phases. This function aggressively strips punctuation and filters out an extended list of stop words, allowing the BM25 algorithm to focus exclusively on highly relevant keywords (e.g., function names, concepts, parameters).

## Performance Analysis
By implementing custom preprocessing and exact path tracking, the retrieval system achieves excellent performance metrics that surpass the project's requirements:
- **Recall@01**: 63.0%
- **Recall@03**: 80.0%
- **Recall@05**: **85.0%** (Exceeds the 80% requirement for documentation)
- **Recall@10**: 91.0%

Answer generation is robust, and cold-start latency remains well under the 60 seconds limit thanks to efficient model loading and strict `torch.OutOfMemoryError` handling.

## Modules & Dependencies

This project relies on a carefully selected stack of Python standard libraries and external packages to ensure robust data validation, efficient retrieval, and seamless AI generation.

### Standard Library
* **`os` & `sys`**: Used for operating system interactions, managing file/directory paths, and handling terminal standard streams and exit codes safely.
* **`pickle`**: Essential for serializing and deserializing the BM25 retrieval index, allowing the system to save its state locally and reload it instantly without recalculating.
* **`logging`**: Implemented across the pipeline to track execution steps and gracefully intercept critical errors (such as Out-Of-Memory exceptions) without polluting the standard output required for JSON evaluation.
* **`re`**: Used for Regular Expressions, specifically to power the custom text preprocessing engine that intelligently tokenizes `snake_case` and `CamelCase` code structures.
* **`uuid`**: Used to generate unique universal identifiers for questions being parsed through the dataset input models.
* **`typing`**: Utilized extensively (`Optional`, `Union`, `Sequence`) to enforce static type hinting, ensuring a predictable and type-safe codebase.

### Third-Party Libraries
* **`pydantic`**: The core of the data validation layer. Used to define strict, type-safe schemas for all inputs and outputs, ensuring the final JSON precisely matches the evaluator's requirements.
* **`langchain` (`langchain_core`, `langchain_text_splitters`, `langchain_community`)**: The backbone of the RAG ingestion and retrieval system. It provides the `RecursiveCharacterTextSplitter` for intelligent, language-aware code chunking, and the `BM25Retriever` for the sparse lexical search.
* **`transformers` (Hugging Face)**: Used to download, initialize, and interact with the local Large Language Model (`Qwen/Qwen3-0.6B`). It handles the tokenization of the prompt and the generation of the contextualized answer.
* **`torch` (PyTorch)**: The underlying deep learning framework required by `transformers` to execute the LLM on local hardware, enabling tensor computations and GPU/CPU memory management.
* **`fire` (Python Fire)**: A library used to automatically and cleanly generate the comprehensive Command-Line Interface (CLI) directly from the `RAGCLI` class.
* **`tqdm`**: Provides the fluid, interactive progress bars seen in the terminal during long-running operations like document chunking and dataset answering.

## Design Decisions
- **`pickle` vs `ChromaDB`**: Although ChromaDB is recommended in the subject for *Semantic Embeddings* (Bonus), the mandatory part requires BM25 or TF-IDF. Since BM25 relies on a sparse lexical matrix rather than dense vectors, `pickle` was chosen as the optimal and native way to serialize the LangChain `BM25Retriever` state locally.
- **Pydantic Separation**: A strict distinction was made between input models (`UnansweredQuestion` using `question`) and output models (`MinimalSearchResults` using `question_str`) to bridge the gap between the provided dataset schema and the evaluator's strict expected JSON output.
- **Fail Fast & Explicit Handling**: Generic `Exception` catching was entirely removed. The system intercepts precise hardware errors (`torch.OutOfMemoryError`), invalid tensors (`ValueError`), and dataset parsing faults (`ValidationError`, `FileNotFoundError`) to ensure complete transparency during execution.

## Challenges Faced
1. **The 2000-Character Dilution Effect:**
   * *Difficulty:* The mandatory large chunk size caused the BM25 index to lose precision, as actual important keywords were drowned in standard documentation vocabulary. 
   * *Solution:* Implementing a shared lexical cleaner (`tools.py`) that filters out all non-essential tokens before ingestion and retrieval.
2. **Double Pathing in Dataset Evaluation:**
   * *Difficulty:* The evaluator expects absolute raw paths, which initially caused an `[Errno 2] No such file or directory` during the generation phase when the CLI attempted to append the base repository path to an already absolute path.
   * *Solution:* Modified the reading logic in the `CLI.py` to directly access the raw path stored in the metadata without redundant joining, which instantly fixed generation speeds.

## Resources
- **LangChain Documentation:** https://python.langchain.com/
- **Transformers (Hugging Face):** https://huggingface.co/docs/transformers/
- **BM25 Algorithm Overview:** Standard lexical search and ranking functions.
- **AI Usage Acknowledgment:** Artificial Intelligence (Google Gemini) was used during this project strictly as a peer-tutor to:
  - Audit and debug strict JSON schema validation errors.
  - Refine the custom BM25 token preprocessing strategy to improve Recall@5.
  - Review and upgrade the Python exception handling architecture to replace generic catches with production-ready, specific error handling (`RuntimeError`, `OSError`). AI was never used to generate unverified logic or bypass understanding.