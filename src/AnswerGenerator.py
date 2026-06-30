# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   AnswerGenerator.py                                   :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/17 10:21:36 by qdecross            #+#    #+#            #
#   Updated: 2026/06/30 09:01:24 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase)
import logging
import torch


class AnswerGenerator:
    """
    LLM-based answer generation from retrieved code snippets.

    Loads a local language model and generates natural language answers
    to user questions based on provided code context.
    """
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B"):
        """
        Load and initialize the language model and tokenizer.

        Args:
            model_name: Hugging Face model identifier (default:
                "Qwen/Qwen3-0.6B").

        Raises:
            OSError: If model files cannot be downloaded or loaded.
            ValueError: If the model configuration is invalid.
            torch.OutOfMemoryError: If insufficient memory to load the model.
        """
        logging.info(f"Loading model {model_name}...")
        try:
            self.tokenizer: PreTrainedTokenizerBase = \
                AutoTokenizer.from_pretrained(model_name)
            self.model: PreTrainedModel = \
                AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype="auto",
                    device_map="auto"
                )
        except OSError as e:
            logging.critical("OSError - Failed to load model "
                             f"files or weights for '{model_name}': {e}")
        except ValueError as e:
            logging.critical(f"ValueError - Invalid model configuration: {e}")
        except torch.OutOfMemoryError as e:
            logging.critical("OOM Error - Insufficient memory "
                             f"to load '{model_name}': {e}")

    def generate_answer(self, question: str,
                        context_snippets: list[str]) -> str:
        """
        Generate a natural language answer using LLM and retrieved context.

        Constructs a prompt from the retrieved snippets and uses the LLM
        to generate a grounded answer based only on provided context.

        Args:
            question: The user's query or question.
            context_snippets: List of code/text blocks retrieved by BM25
                search to use as context for the answer.

        Returns:
            The generated answer text from the LLM, or an error message
            if generation fails.
        """
        if not context_snippets:
            return "I don't have enough context to answer this question."

        full_context = "\n---\n".join(context_snippets)

        prompt = ("You are a strict technical assistant. Read the "
                  "documentation"
                  " snippets below to answer the user's question. "
                  "Pay close attention to bash commands, code blocks, "
                  "and CLI arguments as they often contain the answer. "
                  "Synthesize the answer concisely. If the information is "
                  "missing, reply exactly: 'I don't know based "
                  "on the context.'\n\n"
                  f"Context:\n{full_context}\n\n"
                  f"Question: {question}\n\n"
                  "Answer:")

        try:
            messages = [
                {"role": "user", "content": prompt}
            ]
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )

            model_inputs = self.tokenizer([text], return_tensors="pt").\
                to(self.model.device)

            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=512,
                do_sample=False
            )  # type: ignore[operator]
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].\
                tolist()

            decoded_text = self.tokenizer.decode(
                output_ids,
                skip_special_tokens=True)
            content = str(decoded_text).strip("\n")

            fallback = "I don't know based on the context."

            if content != fallback and fallback in content:
                content = content.replace(fallback, "").strip()

            return content

        except torch.OutOfMemoryError as e:
            logging.critical(f"OOM Error - GPU/CPU memory is saturated: {e}")
            return "System error: Insufficient memory to generate an answer."
        except RuntimeError as e:
            logging.error("RuntimeError - PyTorch model "
                          f"execution failed: {e}")
            return "System error: Model execution failed."
        except ValueError as e:
            logging.error("ValueError - Invalid input format "
                          f"for the tokenizer: {e}")
            return "System error: Invalid input format."
