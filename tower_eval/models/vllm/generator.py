from typing import List

from vllm import LLM, SamplingParams

from tower_eval.models.inference_handler import Generator
from tower_eval.models.output_parsers import check_output_parser, parse_output


class VLLM(Generator):
    """VLLM Generate Wrapper."""

    def __init__(
        self,
        max_tokens: int = 1024,
        stop_sequences: list = ["\n", "\\n", "</s>"],
        seed: int = 42,
        n_gpus: int = 1,
        batch_size: int = 16,
        quantization: str = None,  # "awq", "gptq" or "squeezellm"
        trust_remote_code: bool = True,
        gpu_memory_utilization: float = 0.9,
        temperature: float = 0.0,  # greedy by default
        vllm_sampling_params: dict = {},  # see vllm SamplingParams and pass desired kwargs
        vllm_engine_args: dict = {},  # see vllm LLM and pass desired kwargs
        output_parser: str = None,  # extracts the answer from the outputs, e.g. "cohere_command4"
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        # Checked before loading the model, which can take long.
        check_output_parser(output_parser)
        self.output_parser = output_parser
        self.max_tokens = max_tokens  # actually max new tokens
        if len(stop_sequences) == 0:
            self.stop_sequences = None
        else:
            self.stop_sequences = stop_sequences
        self.temperature = kwargs.get("temperature", temperature)
        self.seed = seed
        self.model_dir = kwargs.get("model_dir")
        self.batch_size = batch_size
        self.quantization = quantization
        self.n_gpus = n_gpus
        self.trust_remote_code = trust_remote_code
        self.gpu_memory_utilization = gpu_memory_utilization
        self.sampling_params = SamplingParams(
            stop=self.stop_sequences,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            **vllm_sampling_params,
        )
        self.model = LLM(
            model=self.model_dir,
            quantization=self.quantization,
            seed=self.seed,
            trust_remote_code=self.trust_remote_code,
            tensor_parallel_size=self.n_gpus,
            gpu_memory_utilization=gpu_memory_utilization,
            **vllm_engine_args,
        )
        self.tokenizer = self.model.get_tokenizer()

    def _generate(self, input_line: str) -> str:
        pass

    def _batch_generate(self, input_lines: List[str]) -> List[str]:
        model_output = self.model.generate(
            input_lines, self.sampling_params, use_tqdm=True
        )
        for output in model_output:
            self.record_line_usage(
                input_tokens=len(output.prompt_token_ids),
                output_tokens=len(output.outputs[0].token_ids),
                truncated=output.outputs[0].finish_reason == "length",
            )
        generations = [output.outputs[0].text for output in model_output]
        if self.output_parser is not None:
            generations = [parse_output(self.output_parser, generation) for generation in generations]
        return generations

    def gpu_indices(self) -> List[int]:
        return list(range(self.n_gpus))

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
        return "vllm"
