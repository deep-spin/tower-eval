# -*- coding: utf-8 -*-
"""
Parsers that extract the answer from the raw outputs of models that wrap it in structural markers.

Issue: Cohere models (e.g. CohereLabs/North-Small-Translate-1.0) reply as "<|START_TEXT|>...<|END_TEXT|>". The
markers are not special tokens, so vllm keeps them in the outputs, and they would end up in the generations and the
scores.
Solution: parse the outputs with Cohere's melody library, which is the parser vllm uses.
"""
from typing import Optional

from cohere_melody import PyFilter, PyFilterOptions

# The keys name output formats, as in the --reasoning-parser option of vllm serve, and the values are the melody
# presets. cohere_command4 is the Command 4 output format of Cohere, used by Command A Plus and North Small
# Translate; a model card says which format the model uses, as the --reasoning-parser value of vllm serve.
OUTPUT_PARSERS = {"cohere_command4": "cmd4"}


def check_output_parser(output_parser: Optional[str]) -> None:
    if output_parser is not None and output_parser not in OUTPUT_PARSERS:
        raise ValueError(
            f"Unknown output_parser {output_parser!r}. The available ones are: {', '.join(OUTPUT_PARSERS)}."
        )


def parse_output(output_parser: str, output: str) -> str:
    """Returns the answer of one output."""
    # As in the model cards: without reasoning, the chat template opens and closes the thinking block in the prompt,
    # so the output starts with the answer. Once reasoning is enabled, the prompt leaves the thinking block open, so
    # start_in_answer must then depend on how the prompt ends.
    options = getattr(PyFilterOptions(), OUTPUT_PARSERS[output_parser])().start_in_answer()
    # A new parser for each output, as it keeps state between calls.
    return PyFilter(options).process_full_text(output).content or ""
