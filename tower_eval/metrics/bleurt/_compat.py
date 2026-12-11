"""Compatibility shims that let bleurt-pytorch (unmaintained) import under transformers 5.x.

Must be imported before ``bleurt_pytorch``. Each shim is a no-op on transformers 4.x.
"""

import sys
import types

import torch
import transformers
import transformers.pytorch_utils as _pytorch_utils

# 1) `find_pruneable_heads_and_indices` was removed in transformers 5. bleurt-pytorch only
#    uses it for attention-head pruning (never while scoring); restore the 4.x implementation.
if not hasattr(_pytorch_utils, "find_pruneable_heads_and_indices"):

    def _find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
        mask = torch.ones(n_heads, head_size)
        heads = set(heads) - already_pruned_heads
        for head in heads:
            head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
            mask[head] = 0
        mask = mask.view(-1).contiguous().eq(1)
        index = torch.arange(len(mask))[mask].long()
        return heads, index

    _pytorch_utils.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices

# 2) transformers 5 merged `tokenization_bert_fast` into `tokenization_bert`.
_BERT_FAST = "transformers.models.bert.tokenization_bert_fast"
try:
    __import__(_BERT_FAST)
except ModuleNotFoundError:
    _mod = types.ModuleType(_BERT_FAST)
    _mod.BertTokenizerFast = transformers.BertTokenizerFast
    sys.modules[_BERT_FAST] = _mod

# 3) transformers 5 dropped `get_extended_attention_mask` / `get_head_mask` from PreTrainedModel.
#    Restore the 4.x encoder-only behaviour (BLEURT is never a decoder) on BLEURT's own base class
#    only, so no other model is affected. Imported here, after shims 1-2 are in place.
from bleurt_pytorch.bleurt.modeling_bleurt import BleurtPreTrainedModel  # noqa: E402

if not hasattr(BleurtPreTrainedModel, "get_extended_attention_mask"):

    def _get_extended_attention_mask(self, attention_mask, input_shape, device=None, dtype=None):
        dtype = self.dtype if dtype is None else dtype
        if attention_mask.dim() == 3:
            extended = attention_mask[:, None, :, :]
        elif attention_mask.dim() == 2:
            extended = attention_mask[:, None, None, :]
        else:
            raise ValueError(
                f"Wrong shape for input_ids (shape {input_shape}) or attention_mask (shape {attention_mask.shape})"
            )
        extended = extended.to(dtype=dtype)
        return (1.0 - extended) * torch.finfo(dtype).min

    BleurtPreTrainedModel.get_extended_attention_mask = _get_extended_attention_mask

if not hasattr(BleurtPreTrainedModel, "get_head_mask"):

    def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
        if head_mask is None:
            return [None] * num_hidden_layers
        if head_mask.dim() == 1:
            head_mask = head_mask[None, None, :, None, None].expand(num_hidden_layers, -1, -1, -1, -1)
        elif head_mask.dim() == 2:
            head_mask = head_mask[:, None, :, None, None]
        head_mask = head_mask.to(dtype=self.dtype)
        return head_mask.unsqueeze(-1) if is_attention_chunked else head_mask

    BleurtPreTrainedModel.get_head_mask = _get_head_mask
