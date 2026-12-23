"""Statistics of a generation (speed, tokens, hardware, versions), stored in its metadata.json."""
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from loguru import logger

# Packages whose version can change the speed or the outputs of each type of model
MODEL_PACKAGES = {
    "vllm": ["vllm", "transformers", "torch"],
    "hf": ["transformers", "torch"],
    "seq2seq": ["transformers", "torch"],
    "litellm": ["litellm"],
    "deepl": ["deepl"],
}


def _run(command: list[str]) -> str | None:
    """Output of a command, or None if it fails: missing information must never stop a generation."""
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def get_versions(model_type: str) -> dict:
    versions = {"python": platform.python_version()}
    for package in ["tower_eval", *MODEL_PACKAGES.get(model_type, [])]:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    repo = Path(__file__).resolve().parents[2]
    if (repo / ".git").exists():
        # "-dirty" is added to the commit if there are uncommitted changes
        versions["tower_eval_commit"] = _run(
            ["git", "-C", str(repo), "describe", "--always", "--dirty", "--exclude", "*", "--abbrev=12"]
        )
    if "torch" in versions:
        import torch

        versions["cuda"] = torch.version.cuda
    return versions


def get_hardware(gpu_indices: list[int]) -> dict:
    """
    gpu_indices: the GPUs the model runs on, counted among the visible ones (as torch does).
    Uses nvidia-smi and not torch, because torch would start CUDA in this process and take GPU memory from vllm.
    """
    hardware = {"gpu_types": [], "n_gpus": len(gpu_indices), "gpu_driver": None}
    visible = [gpu.strip() for gpu in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if gpu.strip()]
    gpu_ids = [visible[i] if i < len(visible) else str(i) for i in gpu_indices]
    if gpu_ids:
        output = _run(
            ["nvidia-smi", f"--id={','.join(gpu_ids)}", "--query-gpu=name,driver_version", "--format=csv,noheader"]
        )
        if output:
            gpus = [line.rsplit(", ", 1) for line in output.splitlines()]
            hardware["gpu_types"] = sorted({gpu[0] for gpu in gpus})
            hardware["gpu_driver"] = gpus[0][-1]
    return hardware


def get_hf_gpu_indices(model) -> list[int]:
    """GPUs over which transformers distributed the model (device_map="auto")."""
    devices = (getattr(model, "hf_device_map", None) or {"": model.device}).values()
    # The devices can be given as 0, "cuda:0" or torch.device("cuda:0"); "cpu" and "disk" are not GPUs.
    names = {f"cuda:{device}" if isinstance(device, int) else str(device) for device in devices}
    return sorted(int(name.split(":")[1]) if ":" in name else 0 for name in names if name.startswith("cuda"))


def count_generated_tokens(token_ids: list[int], pad_token_id: int | None, eos_token_ids: list[int]) -> int:
    """
    Number of tokens generated for a line of a batch, without the padding after the shorter outputs. The end-of-sequence
    token is included, as in vllm.
    """
    n_tokens = len(token_ids)
    while n_tokens > 0 and token_ids[n_tokens - 1] == pad_token_id:
        n_tokens -= 1
    # If the same token is used for padding and for the end of the sequence, the first one is the end of the sequence.
    if n_tokens < len(token_ids) and pad_token_id in eos_token_ids:
        n_tokens += 1
    return n_tokens


def get_eos_token_ids(model) -> list[int]:
    eos_token_id = model.generation_config.eos_token_id
    if eos_token_id is None:
        return []
    return eos_token_id if isinstance(eos_token_id, list) else [eos_token_id]


def get_batch_stats(responses: list[str], seconds: float, line_usage: list[dict]) -> dict:
    """line_usage has the token counts that the model reported for each line; see Generator.record_line_usage."""

    def total(key):
        values = [usage[key] for usage in line_usage]
        # None means unknown (e.g. DeepL has no tokens). A partial sum would be misleading.
        return sum(values) if len(values) == len(responses) and None not in values else None

    return {
        "lines": len(responses),
        "seconds": round(seconds, 4),
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "truncated_lines": total("truncated"),
        "empty_lines": sum(not response.strip() for response in responses),
    }


def keep_batches_of_existing_lines(batches: list[dict], num_processed_lines: int, output_file: str) -> list[dict]:
    """When resuming: the batches that generated the lines that already exist."""
    batches = list(batches)
    # Some lines were removed from the output file, and will be generated again
    while sum(batch["lines"] for batch in batches) > num_processed_lines:
        batches.pop()
    measured_lines = sum(batch["lines"] for batch in batches)
    if measured_lines < num_processed_lines:
        logger.warning(
            f"There are no statistics for {num_processed_lines - measured_lines} of the existing lines of {output_file}. "
            "The generation_stats in its metadata will not include them."
        )
    return batches


def summarize(batches: list[dict], run_info: dict) -> dict:
    """The content of generation_stats. Everything is computed from the batches, so it only covers measured lines."""

    def total(key):
        values = [batch[key] for batch in batches]
        return None if None in values else sum(values)

    def ratio(numerator, denominator):
        return round(numerator / denominator, 2) if numerator is not None and denominator else None

    lines, seconds, output_tokens = total("lines"), total("seconds"), total("output_tokens")
    return {
        "total_time_seconds": round(seconds, 4),
        "lines": lines,
        "input_tokens": total("input_tokens"),
        "output_tokens": output_tokens,
        "lines_per_second": ratio(lines, seconds),
        "output_tokens_per_second": ratio(output_tokens, seconds),
        "average_output_tokens_per_line": ratio(output_tokens, lines),
        "truncated_lines": total("truncated_lines"),
        "empty_lines": total("empty_lines"),
        "last_updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **run_info,
        "batches": batches,
    }
