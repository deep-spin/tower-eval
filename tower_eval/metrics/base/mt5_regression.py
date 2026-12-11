# -*- coding: utf-8 -*-
"""MetricX regression head on top of mT5, compatible with transformers 5.x.

Replaces ``metricx23.models.MT5ForRegression`` from google-research/metricx (and the
ricardorei fork), which no longer imports under transformers 5: it relies on a removed
private constant (``__HEAD_MASK_WARNING_MSG``), on the old ``MT5Stack(config, embed_tokens)``
signature and on head-mask arguments that were dropped.

MetricX checkpoints use the same parameter layout as ``MT5ForConditionalGeneration``
(``shared``, ``encoder``, ``decoder``, ``lm_head``), so they load directly into this
subclass. Scoring is a single decoder step from token id 0; the score is the logit of
``<extra_id_10>`` (id 250089), clipped to [0, 25] -- exactly as in the original code.
"""
import dataclasses
from typing import Optional

import torch
from torch import nn
from transformers import MT5ForConditionalGeneration
from transformers.modeling_outputs import ModelOutput

_SCORE_TOKEN_ID = 250089  # <extra_id_10>


@dataclasses.dataclass
class MT5ForRegressionOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    predictions: Optional[torch.FloatTensor] = None


class MT5ForRegression(MT5ForConditionalGeneration):
    """mT5 model with the MetricX regression head."""

    # transformers 5 forces ``MT5Config.tie_word_embeddings = True`` even though MetricX
    # checkpoints serialize ``false`` and ship their own ``lm_head``. Never tie ``lm_head``
    # to the input embeddings, or the regression head would be overwritten.
    _tied_weights_keys = {
        "encoder.embed_tokens.weight": "shared.weight",
        "decoder.embed_tokens.weight": "shared.weight",
    }

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> MT5ForRegressionOutput:
        encoder_outputs = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        )
        # One step of dummy input for the decoder.
        decoder_input_ids = torch.zeros(
            (input_ids.size(0), 1), dtype=torch.long, device=input_ids.device
        )
        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=encoder_outputs.last_hidden_state,
            encoder_attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        sequence_output = decoder_outputs.last_hidden_state

        if self.lm_head.weight is self.shared.weight:
            # Rescale output before projecting on vocab (as in the original MetricX code).
            # Checked on the weights, not on ``config.tie_word_embeddings``: see above.
            sequence_output = sequence_output * (self.model_dim**-0.5)

        lm_logits = self.lm_head(sequence_output)
        predictions = torch.clamp(lm_logits[:, 0, _SCORE_TOKEN_ID], 0, 25)

        loss = None
        if labels is not None:
            labels = labels.to(predictions.device)
            loss = nn.MSELoss()(predictions.view(-1), labels.view(-1))

        return MT5ForRegressionOutput(loss=loss, predictions=predictions)
