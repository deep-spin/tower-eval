# -*- coding: utf-8 -*-
from comet import download_model, load_from_checkpoint

from tower_eval.metrics.base.metrics_handler import Metric
from tower_eval.metrics.base.result_handler import MetricResult


class BaseCOMETResult(MetricResult):
    """
    COMET Result Handler.
    """

    def __init__(
        self,
        result: float,
    ) -> None:
        super().__init__(result)


class BaseCOMET(Metric):
    def __init__(self, model: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.comet_model = model
        model_path = download_model(model)
        self.model = load_from_checkpoint(model_path)
        self.model.eval()

    def load_gold_data(self, gold_data):
        pass

    def make_samples(
        self, sources: list[str], hypotheses: list[str], references: list[str] = None
    ):
        pass

    def run(
        self,
        hypothesis_path,
        gold_data_path,
        gpus: int = 1,
        batch_size: int = 16,
        comet_model: str = None,
        **kwargs
    ) -> dict:
        # Issue: comet_model was documented, but silently ignored. So setting it to another model gave the scores of
        # the default one.
        # Solution: each metric has a fixed model, so that its name always tells which model the scores come from.
        # Asking for another model is an error that points to the other metrics.
        if comet_model is not None and comet_model != self.comet_model:
            raise ValueError(
                f"The metric {self.metric_name()} always uses {self.comet_model}, so comet_model can't be set to "
                f"{comet_model}. Remove comet_model and use the metric of that model instead: comet, comet_kiwi, "
                "comet_kiwi_23_xxl, xcomet_xl, xcomet_xxl, xcomet_qe_xl or xcomet_qe_xxl (see the README)."
            )
        hypotheses, gold_data = self._handle_inputs(hypothesis_path, gold_data_path)
        references, sources = self.load_gold_data(gold_data)
        result = self.evaluate(hypotheses, references, sources, gpus, batch_size)
        result.print_result(self.metric_name())
        return result.format_result(self.metric_name())

    def evaluate(
        self, hypotheses: list, references: list, sources: list, gpus, batch_size
    ) -> BaseCOMETResult:
        """
        Evaluate function receives the hypotheses and the references and returns a COMETResult object.

        :param hypotheses: List of the MT outputs (sentences).
        :param references: List of the reference sentences.
        :param sources: List of source sentences
        """
        samples = self.make_samples(sources, hypotheses, references)

        outputs = self.model.predict(
            samples=samples,
            batch_size=batch_size,
            gpus=gpus,
            accelerator="auto",
        )
        system_score, segments_scores = outputs.system_score, outputs.scores

        comet_result = BaseCOMETResult(
            {
                "system_score": system_score,
                "segments_scores": segments_scores,
            }
        )
        return comet_result

    def process_result(self, result) -> MetricResult:
        pass

    @staticmethod
    def metric_name():
        pass


class RefCOMET(BaseCOMET):
    def __init__(self, model: str, **kwargs) -> None:
        super().__init__(model, **kwargs)

    def load_gold_data(self, gold_data):
        references, sources = gold_data["ref"], gold_data["src"]
        return references, sources

    def make_samples(
        self, sources: list[str], hypotheses: list[str], references: list[str]
    ):
        samples = {"src": sources, "mt": hypotheses, "ref": references}
        samples = [dict(zip(samples, t)) for t in zip(*samples.values())]
        return samples


class QECOMET(BaseCOMET):
    def __init__(self, model: str, **kwargs) -> None:
        super().__init__(model, **kwargs)

    def load_gold_data(self, gold_data):
        references, sources = None, gold_data["src"]
        return references, sources

    def make_samples(
        self, sources: list[str], hypotheses: list[str], references: list[str] = None
    ):
        samples = {"src": sources, "mt": hypotheses}
        samples = [dict(zip(samples, t)) for t in zip(*samples.values())]
        return samples
