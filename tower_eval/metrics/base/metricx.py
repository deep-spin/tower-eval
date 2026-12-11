# -*- coding: utf-8 -*-
import torch
from datasets import Dataset
from tower_eval.metrics.base import mt5_regression as models
from transformers import AutoTokenizer

from tower_eval.metrics.base.metrics_handler import Metric
from tower_eval.metrics.base.result_handler import MetricResult


class BaseMetricXResult(MetricResult):
    """
    MetricX Result Handler.
    """

    def __init__(
        self,
        result: float,
    ) -> None:
        super().__init__(result)


class BaseMetricX(Metric):
    def __init__(
        self, tokenizer: str, model: str, max_input_length: int, **kwargs
    ) -> None:
        if torch.cuda.is_available():
            # This refers to the first visible GPU
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        super().__init__(**kwargs)
        self.max_input_length = max_input_length
        self.model = models.MT5ForRegression.from_pretrained(model)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def load_gold_data(gold_data):
        pass

    @staticmethod
    def make_samples(
        sources: list[str], hypotheses: list[str], references: list[str] = None
    ):
        pass

    @staticmethod
    def _make_input(example):
        pass

    def run(self, hypothesis_path, gold_data_path, **kwargs) -> dict:
        hypotheses, gold_data = self._handle_inputs(hypothesis_path, gold_data_path)
        references, sources = self.load_gold_data(gold_data)
        result = self.evaluate(sources, hypotheses, references)
        result.print_result(self.metric_name())
        return result.format_result(self.metric_name())

    def process_result(self, result) -> MetricResult:
        pass

    def evaluate(
        self, sources: list, hypotheses: list, references: list
    ) -> BaseMetricXResult:
        """
        Evaluate function receives the hypotheses and the references and returns a COMETResult object.

        :param hypotheses: List of the MT outputs (sentences).
        :param references: List of the reference sentences.
        """

        def _tokenize(example):
            return self.tokenizer(
                example["input"],
                max_length=self.max_input_length,
                truncation=True,
                padding=False,
            )

        def _remove_eos(example):
            example["input_ids"] = example["input_ids"][:-1]
            example["attention_mask"] = example["attention_mask"][:-1]
            return example

        samples = self.make_samples(
            sources=sources, hypotheses=hypotheses, references=references
        )
        ds = Dataset.from_list(samples)
        ds = ds.map(self._make_input)
        ds = ds.map(_tokenize)
        ds = ds.map(_remove_eos)
        ds.set_format(
            type="torch",
            columns=["input_ids", "attention_mask"],
            device=self.device,
            output_all_columns=True,
        )
        with torch.no_grad():
            predictions = [
                self.model(
                    sample["input_ids"], sample["attention_mask"]
                ).predictions.item()
                for sample in ds.iter(batch_size=1)
            ]
        metricx_result = BaseMetricXResult(
            {
                "system_score": sum(predictions) / len(predictions),
                "segments_scores": predictions,
            }
        )
        return metricx_result

    @staticmethod
    def metric_name():
        pass


class RefMetricX(BaseMetricX):
    def __init__(self, tokenizer: str, model: str, **kwargs) -> None:
        super().__init__(
            model=model, tokenizer=tokenizer, max_input_length=1024, **kwargs
        )

    @staticmethod
    def load_gold_data(gold_data):
        references, sources = gold_data["ref"], None

        return references, sources

    @staticmethod
    def make_samples(
        hypotheses: list[str], references: list[str], sources: list[str] = None
    ):
        return [
            {"hypothesis": h, "reference": r} for h, r in zip(hypotheses, references)
        ]

    @staticmethod
    def _make_input(example):
        example["input"] = (
            "candidate: "
            + example["hypothesis"]
            + " reference: "
            + example["reference"]
        )
        return example


class RefMetricX_24(BaseMetricX):
    def __init__(self, tokenizer: str, model: str, **kwargs) -> None:
        super().__init__(
            model=model, tokenizer=tokenizer, max_input_length=1536, **kwargs
        )

    @staticmethod
    def load_gold_data(gold_data):
        references, sources = gold_data["ref"], gold_data["src"]

        return references, sources

    @staticmethod
    def make_samples(
        hypotheses: list[str], references: list[str], sources: list[str] = None
    ):
        return [
            {"hypothesis": h, "reference": r, "source": s}
            for h, r, s in zip(hypotheses, references, sources)
        ]

    @staticmethod
    def _make_input(example):
        example["input"] = (
            "source: "
            + example["source"]
            + " candidate: "
            + example["hypothesis"]
            + " reference: "
            + example["reference"]
        )
        return example


class QEMetricX(BaseMetricX):
    def __init__(self, tokenizer: str, model: str, **kwargs) -> None:
        super().__init__(
            model=model, tokenizer=tokenizer, max_input_length=1024, **kwargs
        )

    @staticmethod
    def load_gold_data(gold_data):
        references, sources = None, gold_data["src"]

        return references, sources

    @staticmethod
    def make_samples(
        sources: list[str], hypotheses: list[str], references: list[str] = None
    ):
        return [{"hypothesis": h, "source": s} for h, s in zip(hypotheses, sources)]

    @staticmethod
    def _make_input(example):
        example["input"] = (
            "candidate: " + example["hypothesis"] + " source: " + example["source"]
        )
        return example


class QEMetricX_24(BaseMetricX):
    def __init__(self, tokenizer: str, model: str, **kwargs) -> None:
        super().__init__(
            model=model, tokenizer=tokenizer, max_input_length=1536, **kwargs
        )

    @staticmethod
    def load_gold_data(gold_data):
        references, sources = None, gold_data["src"]

        return references, sources

    @staticmethod
    def make_samples(
        sources: list[str], hypotheses: list[str], references: list[str] = None
    ):
        return [{"hypothesis": h, "source": s} for h, s in zip(hypotheses, sources)]

    @staticmethod
    def _make_input(example):
        example["input"] = (
            "source: " + example["source"] + " candidate: " + example["hypothesis"]
        )
        return example
