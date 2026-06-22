# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   AnswerGenerator.py                                   :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/17 10:21:36 by qdecross            #+#    #+#            #
#   Updated: 2026/06/22 10:55:29 by qdecross           ###   ########.fr      #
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
    Handles loading the local LLM and generating answers based
    on provided context.
    """
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B"):
        """
        Initialize the language model and tokenizer.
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
        Constructs a prompt from the retrieved snippets and queries the LLM.

        Args:
            question (str): The user's query.
            context_snippets (list[str]): A list of code/text blocks retrieved
            by BM25.

        Returns:
            str: The generated answer from the LLM.
        """
        if not context_snippets:
            return "I don't have enough context to answer this question."

        full_context = "\n---\n".join(context_snippets)

        prompt = f"""You are a precise coding assistant.
        Answer the user's question using ONLY the information found
        in the Context below.

        Rules:
        1. If the context contains the answer, output the
        answer directly and stop.
        2. If the context does NOT contain the answer,
        output EXACTLY: "I don't know based on the context."
        3. Do NOT combine the answer and the fallback phrase.

        Context:
        {full_context}

        Question: {question}
        Answer:"""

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
                max_new_tokens=512
            )  # type: ignore[operator]
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].\
                tolist()

            decoded_text = self.tokenizer.decode(
                output_ids,
                skip_special_tokens=True)
            content = str(decoded_text).strip("\n")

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
