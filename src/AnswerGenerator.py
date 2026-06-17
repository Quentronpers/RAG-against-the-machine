# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   AnswerGenerator.py                                   :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/17 10:21:36 by qdecross            #+#    #+#            #
#   Updated: 2026/06/17 10:44:14 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from transformers import AutoModelForCausalLM, AutoTokenizer
import logging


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
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype="auto",
                device_map="auto"
            )
        except Exception as e:
            logging.error(f"Failed to load the model: {e}")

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

        prompt = f"""You are a helpful coding assistant.
        Answer the question using ONLY the context provided below.
        If the context does not contain the answer, say "I don't know based
        on the context."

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
                max_new_tokens=32768
            )
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].\
                tolist()

            content = self.tokenizer.decode(
                output_ids,
                skip_special_tokens=True).strip("\n")

            return content

        except Exception as e:
            logging.error(f"Error during generation: {e}")
            return "An error occurred during answer generation."
