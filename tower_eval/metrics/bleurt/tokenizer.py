# -*- coding: utf-8 -*-
"""SentencePiece tokenizer for BLEURT-20 checkpoints, independent of the transformers version.

Under transformers 5, ``bleurt_pytorch.BleurtTokenizer`` silently returns a WordPiece tokenizer
with an empty vocabulary for the SentencePiece-based BLEURT-20 checkpoints (almost every token
becomes ``[UNK]``), and its SentencePiece fallback (built on the new ``DebertaV2Tokenizer``)
drops the leading ``▁`` of each segment. Both change BLEURT scores without raising an error.

This class calls ``sentencepiece`` directly and reproduces the transformers 4.x
``BleurtSPTokenizer`` output exactly: ``[CLS] reference [SEP] candidate [SEP]``, token types 0/1,
``longest_first`` truncation and right padding with id 0.
"""
from typing import List, Optional

import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from transformers import BatchEncoding


class BleurtSentencePieceTokenizer:
    def __init__(self, vocab_file: str, model_max_length: int = 512) -> None:
        self.sp = spm.SentencePieceProcessor(model_file=vocab_file)
        self.cls_token_id = self.sp.piece_to_id("[CLS]")
        self.sep_token_id = self.sp.piece_to_id("[SEP]")
        self.pad_token_id = self.sp.piece_to_id("[PAD]")
        self.model_max_length = model_max_length

    @classmethod
    def from_pretrained(cls, name_or_path: str, **kwargs) -> "BleurtSentencePieceTokenizer":
        return cls(hf_hub_download(name_or_path, "spm.model"), **kwargs)

    @staticmethod
    def _truncate_longest_first(a: List[int], b: List[int], to_remove: int) -> None:
        for _ in range(to_remove):
            if len(a) > len(b):
                a.pop()
            else:
                b.pop()

    def __call__(
        self,
        references: List[str],
        candidates: List[str],
        padding: str = "longest",
        truncation: bool = True,
        max_length: Optional[int] = None,
        return_tensors: str = "pt",
    ) -> BatchEncoding:
        max_length = max_length or self.model_max_length
        input_ids, token_type_ids = [], []
        for ref, cand in zip(references, candidates):
            a, b = self.sp.encode(ref), self.sp.encode(cand)
            overflow = len(a) + len(b) + 3 - max_length
            if truncation and overflow > 0:
                self._truncate_longest_first(a, b, overflow)
            input_ids.append([self.cls_token_id] + a + [self.sep_token_id] + b + [self.sep_token_id])
            token_type_ids.append([0] * (len(a) + 2) + [1] * (len(b) + 1))

        width = max(map(len, input_ids))
        attention_mask = [[1] * len(x) + [0] * (width - len(x)) for x in input_ids]
        input_ids = [x + [self.pad_token_id] * (width - len(x)) for x in input_ids]
        token_type_ids = [x + [0] * (width - len(x)) for x in token_type_ids]
        return BatchEncoding(
            {
                "input_ids": torch.tensor(input_ids),
                "token_type_ids": torch.tensor(token_type_ids),
                "attention_mask": torch.tensor(attention_mask),
            }
        )
