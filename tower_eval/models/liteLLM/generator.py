# -*- coding: utf-8 -*-
import logging
import os
from concurrent.futures import ThreadPoolExecutor

from loguru import logger
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from tower_eval.models.inference_handler import Generator

# Arguments handled by the Generator base class.
BASE_ARGS = {"batch_size", "strip", "use_chat_template"}


class LiteLLM(Generator):
    """Inference with API-based models through LiteLLM: OpenAI, Anthropic, Gemini (Vertex AI or
    Google AI Studio), Cohere, OpenAI-compatible servers (e.g. vllm serve) and any other provider
    LiteLLM supports. See https://docs.litellm.ai/docs/providers for the model names and the
    environment variables each provider reads its credentials from.

    Args:
        model (str): LiteLLM model name, with the provider prefix; e.g. "openai/gpt-4o-mini",
            "anthropic/claude-sonnet-4-5", "vertex_ai/gemini-2.5-flash".
        temperature (float, optional): Sampling temperature. Defaults to 0.0. Set it to None to
            use the provider's default (needed for models that don't accept it, e.g. OpenAI's
            reasoning models).
        max_tokens (int, optional): Maximum number of tokens to generate. Defaults to 1024.
        top_p (float, optional): Nucleus sampling cutoff. Not sent if None (default).
        frequency_penalty (float, optional): Not sent if None (default). Not supported by every
            provider (e.g. Anthropic).
        presence_penalty (float, optional): Not sent if None (default). Not supported by every
            provider (e.g. Anthropic).
        stop_sequences (list[str], optional): Strings that stop the generation. Not sent if empty.
        system_prompt (str, optional): System message sent before each instruction.
        retry_max_attempts (int, optional): Maximum number of attempts per request, the first one
            included. Only transient errors (rate limits, timeouts, connection and server errors)
            are retried. Defaults to 1.
        retry_max_interval (int, optional): Maximum wait between attempts, in seconds. Defaults to 10.
        retry_min_interval (int, optional): Minimum wait between attempts, in seconds. Defaults to 4.
        retry_multiplier (int, optional): Multiplier of the exponential wait. Defaults to 1.
        completion_args (dict, optional): Extra arguments passed as they are to litellm.completion;
            e.g. api_base and api_key (OpenAI-compatible servers), vertex_project and
            vertex_location, reasoning_effort, drop_params.
        batch_size (int, optional): Number of requests sent concurrently. Defaults to 1.
    """

    def __init__(
        self,
        model: str = "",
        temperature: float | None = 0.0,
        max_tokens: int = 1024,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        stop_sequences: list[str] | None = None,
        system_prompt: str | None = None,
        retry_max_attempts: int = 1,
        retry_max_interval: int = 10,
        retry_min_interval: int = 4,
        retry_multiplier: int = 1,
        completion_args: dict | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        unknown_args = set(kwargs) - BASE_ARGS
        if unknown_args:
            logger.warning(
                f"Ignoring unknown arguments of the litellm model: {sorted(unknown_args)}. "
                "Use completion_args to pass extra arguments to litellm.completion."
            )
        if not model:
            raise ValueError("The litellm model needs the 'model' argument, e.g. 'openai/gpt-4o-mini'.")
        if self.batch_size < 1:
            raise ValueError("batch_size of the litellm model must be at least 1.")

        # By default, LiteLLM downloads its model price map from GitHub every time it is imported.
        # We don't need up-to-date prices, so use the copy bundled with the package (unless the
        # user set this variable). Importing LiteLLM here, and not at the top of the module, also
        # keeps it from being imported in runs that don't use it.
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm

        self.litellm = litellm
        # Keep LiteLLM's own warnings and errors, but not its info/debug messages, nor the
        # "Give Feedback / Get Help" banner it prints on every exception (i.e. on every retry).
        logging.getLogger("LiteLLM").setLevel(logging.WARNING)
        litellm.suppress_debug_info = True

        self.system_prompt = system_prompt
        self.model_args = {"model": model, "max_completion_tokens": max_tokens}
        optional_args = {
            "temperature": temperature,
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "stop": stop_sequences or None,
        }
        # Only send what is set, so that each provider gets only the arguments it supports.
        self.model_args |= {k: v for k, v in optional_args.items() if v is not None}
        self.model_args |= completion_args or {}
        # Turn off LiteLLM's retries: they are handled by self.retryer (below), with the retry_*
        # arguments of the config. We don't rely on LiteLLM's num_retries because its retries:
        # - for most providers, are sent right away, without waiting between attempts, which
        #   doesn't help with rate limits or busy servers;
        # - also include errors that can't succeed on a new attempt (e.g. a bad request);
        # - for OpenAI, come on top of the retries of the OpenAI client itself;
        # - ignore retry_min_interval, retry_max_interval and retry_multiplier.
        # self.retryer waits with an exponential backoff, only retries transient errors, and behaves
        # the same for all providers. With num_retries=0, retry_max_attempts: 1 means one attempt.
        self.model_args["num_retries"] = 0

        self.retryer = Retrying(
            stop=stop_after_attempt(retry_max_attempts),
            wait=wait_random_exponential(
                multiplier=retry_multiplier, min=retry_min_interval, max=retry_max_interval
            ),
            retry=retry_if_exception_type(
                (
                    litellm.RateLimitError,
                    litellm.Timeout,
                    litellm.APIConnectionError,
                    litellm.InternalServerError,
                    litellm.ServiceUnavailableError,
                )
            ),
            reraise=True,
        )

    def _generate(self, input_line: str) -> str:
        """Sends one instruction to the model and returns the generated text.

        Args:
            input_line (str): Instruction for the model.

        Returns:
            str: Generated text ("" if the model returned no text).
        """
        # Build messages for chat completion
        messages = []
        # Add system message if provided
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        # Add user message
        messages.append({"role": "user", "content": input_line})

        response = self.retryer(
            self.litellm.completion, **self.model_args, messages=messages
        )
        if not getattr(response, "choices", None):
            raise ValueError(f"Invalid response from LiteLLM: {response}")
        choice = response.choices[0]
        content = choice.message.content or ""
        # The output tokens include the reasoning tokens, if the model has them
        usage = getattr(response, "usage", None)
        self.record_line_usage(
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            truncated=choice.finish_reason == "length",
        )
        if not content.strip():
            logger.warning(
                f"Empty output (finish_reason: {choice.finish_reason}). If it is 'length', the "
                "model (e.g. a reasoning model) used all max_tokens before writing the output."
            )
        elif choice.finish_reason == "length":
            logger.warning("Output truncated: the model reached max_tokens.")
        return content

    def _batch_generate(self, batch: list[str]) -> list[str]:
        """Sends the requests of the batch concurrently; the outputs keep the order of the batch."""
        if len(batch) == 1:
            return [self._generate(batch[0])]
        with ThreadPoolExecutor(max_workers=len(batch)) as executor:
            return list(executor.map(self._generate, batch))

    @staticmethod
    def model_name():
        return "litellm"