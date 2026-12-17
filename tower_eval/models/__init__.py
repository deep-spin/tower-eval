from tower_eval.models.deepl.generator import DeepL
from tower_eval.models.hf.generator import HF
from tower_eval.models.liteLLM.generator import LiteLLM
from tower_eval.models.seq2seq.generator import Seq2Seq
from tower_eval.models.vllm.generator import VLLM

available_models = {
    model.model_name(): model for model in [VLLM, HF, Seq2Seq, LiteLLM, DeepL]
}
