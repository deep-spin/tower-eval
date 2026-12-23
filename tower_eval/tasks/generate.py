import sys
import time
from pathlib import Path

from jsonargparse import CLI
from loguru import logger
from tower_eval.models import available_models
from tower_eval.utils import (
    SETUP_CHANGED_HINT,
    check_existing_generation,
    get_generation_setup,
    get_langs,
    make_dir_if_not_exists,
    parse_yaml_config,
)

LOCAL_MODEL_TYPES = {"vllm", "hf", "seq2seq"}


def check_batch_size(model_type: str, model_args: dict) -> str:
    """Returns what is wrong with the batch_size of a local model, or an empty string if it is valid or not set."""
    # Issue: an invalid batch_size (e.g. "auto", or a number in quotes) only crashed after loading the model, with an
    # error that didn't mention batch_size.
    # Solution: check it before loading any model.
    if model_type not in LOCAL_MODEL_TYPES or "batch_size" not in model_args:
        return ""
    batch_size = model_args["batch_size"]
    # type() and not isinstance(), because True and False are also integers for isinstance()
    if type(batch_size) is int and (batch_size > 0 or batch_size == -1):
        return ""
    return f"batch_size must be a positive integer or -1 (all the lines at once), but it is {batch_size!r}."


def get_generation_paths(configs: dict, model: dict, task_name: str, subtask: str) -> tuple[Path, Path, Path]:
    """Paths of the instructions, of the generations and of their metadata."""
    input_file = Path(configs.get("gen_data_dir")) / task_name / subtask / "instructions.txt"
    output_path = Path(configs.get("gen_output_dir")) / task_name / subtask / model["type"] / model["name"]
    return input_file, output_path / "generation.txt", output_path / "metadata.json"


def load_model(model_class: type, model_args: dict):
    start_time = time.perf_counter()
    model = model_class(**model_args)
    model.model_load_time = round(time.perf_counter() - start_time, 2)
    return model


def find_setup_mismatches(configs: dict, model: dict) -> dict[str, str]:
    """
    Finds the subtasks whose existing generations were made with a different setup, without loading the model.
    Returns the explanation for each of them, with "<task>/<subtask>" as key.
    """
    if configs.get("overwrite_generations", False):
        return {}
    mismatches = {}
    for task in configs.get("tasks"):
        for subtask in task.get("subtasks"):
            input_file, output_file, metadata_file = get_generation_paths(configs, model, task["name"], subtask)
            mismatch = check_existing_generation(output_file, metadata_file, model.get("arguments") or {}, input_file)
            if mismatch:
                mismatches[f"{task['name']}/{subtask}"] = mismatch
    return mismatches


def generate(
    i: int,
    config_path: str,
    available_models: dict = available_models,
    overwrite_generations: bool | None = None,
    skip_subtasks: list[str] | None = None,
) -> None:
    """
    Runs the i-th model of the config on all its subtasks, except skip_subtasks (given as "<task>/<subtask>").
    """
    configs = parse_yaml_config(config_path, overwrite_generations=overwrite_generations)
    logger.remove()
    logger.add(
        sys.stderr,
        colorize=True,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
    )
    overwrite_generations = configs.get("overwrite_generations", False)
    tasks = configs.get("tasks")
    model_config = configs.get("models")[i]
    model_name = model_config.get("name")
    model_type = model_config.get("type")
    model_args = model_config.get("arguments")
    model_args = {} if not model_args else model_args
    model = load_model(available_models[model_type], model_args)
    for task in tasks:
        task_name = task.get("name")
        subtasks = task.get("subtasks")
        for subtask, _ in subtasks.items():
            if f"{task_name}/{subtask}" in (skip_subtasks or []):
                continue
            input_file, output_file, metadata_file = get_generation_paths(configs, model_config, task_name, subtask)
            make_dir_if_not_exists(output_file)
            logger.opt(colors=True).info(
                f"Running inference for task: <yellow> {task_name} </yellow>, subtask: <green> {subtask} </green> with model: <red> {model_type}/{model_name} </red> saving to: <red> {output_file} </red>"
            )

            lp = subtask.split(".")[-1]
            src_lang, tgt_lang = get_langs(lp)

            model.source_language = src_lang
            model.target_language = tgt_lang
            model.generation_with_resume(
                input_file=input_file,
                output_file=output_file,
                metadata=configs,
                metadata_file=metadata_file,
                overwrite_generations=overwrite_generations,
                generation_setup=get_generation_setup(model_args, input_file),
            )


def simple_generate(
    input_paths: list[str],
    output_paths: list[str],
    model_path: str,
    model_type: str,
    model_args: dict,
    available_models: dict,
    overwrite_generations: bool = False,
):
    model_path_key = "model_dir" if model_type == "vllm" else "model"
    model_args[model_path_key] = model_path
    invalid_batch_size = check_batch_size(model_type, model_args)
    if invalid_batch_size:
        logger.error(invalid_batch_size)
        sys.exit(1)
    # The output files can be in the same folder, so each of them gets its own metadata file.
    runs, mismatches = [], []
    for input_path, output_path in zip(input_paths, output_paths):
        output_path = Path(output_path)
        metadata_path = output_path.with_name(f"{output_path.name}.metadata.json")
        mismatch = (
            "" if overwrite_generations
            else check_existing_generation(output_path, metadata_path, model_args, input_path)
        )
        if mismatch:
            mismatches.append(mismatch)
        else:
            runs.append((input_path, output_path, metadata_path))
    # Don't load the model if there is nothing to run
    if runs:
        model = load_model(available_models[model_type], model_args)
    metadata = {
        "model_type": model_type,
        "model_args": model_args,
    }
    for input_path, output_path, metadata_path in runs:
        model.generation_with_resume(
            input_file=input_path,
            output_file=output_path,
            metadata=metadata,
            metadata_file=metadata_path,
            overwrite_generations=overwrite_generations,
            generation_setup=get_generation_setup(model_args, input_path),
        )
    if mismatches:
        logger.error("Some of the outputs were not generated:\n" + "\n".join([*mismatches, SETUP_CHANGED_HINT]))
        sys.exit(1)


if __name__ == "__main__":
    CLI([generate], as_positional=False)
