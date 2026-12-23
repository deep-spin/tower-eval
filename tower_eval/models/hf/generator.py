import torch
import sys
from loguru import logger

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteriaList,
    StopStringCriteria,
)
from typing import List
from tower_eval.models.generation_stats import count_generated_tokens, get_eos_token_ids, get_hf_gpu_indices
from tower_eval.models.inference_handler import Generator
logger.add(
        sys.stderr,
        colorize=True,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
    )

class HF(Generator):
    """HF Generate Wrapper."""

    def __init__(
        self,
        max_tokens: int = 1024,
        stop_sequences: list = ["\n", "\\n", "</s>"],
        seed: int = 42,
        batch_size: int = 16,
        trust_remote_code: bool = True,
        temperature: float = 0.0,
        strip_output: bool = False,
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = seed
        self.model_dir = kwargs.get("model_dir")
        self.batch_size = batch_size
        self.trust_remote_code = trust_remote_code
        self.strip_output = strip_output
        self.do_sample = kwargs.get("do_sample", False)
        self.top_p = kwargs.get("top_p")
        self.top_k = kwargs.get("top_k")
        if not self.do_sample and self.temperature == 0.0:
            logger.opt(colors=True).warning("<red>For greedy decoding you should only set</red> <yellow>do_sample</yellow> <red>to</red> <yellow>False</yellow> "
                                            "<red>and</red> <yellow>temperature</yellow> <red>to</red> <yellow>0.0</yellow>."
                                            "<red> I am going to set</red> <yellow>do_sample=False</yellow> <red>and</red> <yellow>temperature=None</yellow> <red>which will result in greedy generation.</red>")
            self.do_sample = False
            self.temperature = None
        # load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir, 
            trust_remote_code=self.trust_remote_code,
            padding_side='left'
        )
        if stop_sequences:
            self.stopping_criteria = StoppingCriteriaList(
                [StopStringCriteria(self.tokenizer, stop_sequences)]
            )
        else:
            self.stopping_criteria = None

        # Set up device configuration
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            trust_remote_code=self.trust_remote_code,
            device_map="auto",
        )

        torch.manual_seed(self.seed)

    def _generate(self, input_line: str) -> str:
        """Generate text for a single input."""

        # Tokenize input
        inputs = self.tokenizer(
            input_line, return_token_type_ids=False, return_tensors="pt"
        ).to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_tokens,
            stopping_criteria=self.stopping_criteria,
            temperature=self.temperature,
            do_sample=self.do_sample,
            top_p=self.top_p,
            top_k=self.top_k,
        )
        # decode only the generated part of the text
        generated_text = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1] : -1]  # exclude stopping tokens
        )

        if self.strip_output:
            generated_text = generated_text.strip()

        return generated_text

    def _batch_generate(self, input_lines: List[str]) -> List[str]:
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        inputs = self.tokenizer(
            input_lines,
            return_token_type_ids=False,
            padding=True,
            truncation=True,
            return_tensors="pt",
            return_attention_mask=True
        ).to(self.device)
        model_output = self.model.generate(
            **inputs,
            max_new_tokens=self.max_tokens,
            stopping_criteria=self.stopping_criteria,
            pad_token_id=self.tokenizer.pad_token_id,
            temperature=self.temperature,
            do_sample=self.do_sample,
            top_p=self.top_p,
            top_k=self.top_k,
        )
        # With left padding, every row of the batch has the padded length, so the generated tokens
        # start at the same position in all of them. (Counting each row's non-zero token ids, as
        # before, included the end of the prompt in the output when the pad token id is 0, e.g.
        # Gemma, or when the prompt contains token id 0.)
        prompt_length = inputs["input_ids"].shape[1]
        generations = []
        input_lengths = inputs["attention_mask"].sum(dim=1).tolist()
        eos_token_ids = get_eos_token_ids(self.model)
        for input_length, output in zip(input_lengths, model_output):
            token_ids = output[prompt_length:].tolist()
            n_tokens = count_generated_tokens(token_ids, self.tokenizer.pad_token_id, eos_token_ids)
            self.record_line_usage(
                input_tokens=input_length,
                output_tokens=n_tokens,
                truncated=n_tokens >= self.max_tokens and token_ids[n_tokens - 1] not in eos_token_ids,
            )
            # Decode only the newly generated tokens
            generated_text = self.tokenizer.decode(
                output[prompt_length:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
            if self.strip_output:
                generated_text = generated_text.strip()
            generations.append(generated_text)
        return generations

    def gpu_indices(self) -> List[int]:
        return get_hf_gpu_indices(self.model)

    def has_chat_template(self) -> bool:
        return getattr(self.tokenizer, "chat_template", None) is not None

    def apply_chat_template(self, input_line: str) -> str:
        if self.system_prompt is not None:
            messages = [{"role": "system", "content": self.system_prompt}]
        else:
            messages = []
        messages.append({"role": "user", "content": input_line})
        input_line = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            chat_template=(
                None
                if self.model_dir
                not in [
                    "openGPT-X/Teuken-7B-instruct-research-v0.4",
                    "openGPT-X/Teuken-7B-instruct-commercial-v0.4",
                ]
                else "EN"
            ),
        )
        return input_line

    @staticmethod
    def model_name():
        return "hf"
