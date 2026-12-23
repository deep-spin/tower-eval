# -*- coding: utf-8 -*-
"""
Tower-Eval command line interface (CLI)
==============
Composed by 4 main commands:
    - prepare       Used to prepare the test data with the given prompt so that you can directly use to run the tests
    - generate      Used to generate the hypotheses with the given prompt.
    - evaluate      Used to run the evaluation metrics.
    - gen-eval      Used to first run the generation and then the evaluation on the produced hypotheses.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
from loguru import logger

from tower_eval.metrics import available_metrics
from tower_eval.models import available_models
from tower_eval.tasks.generate import check_batch_size, find_setup_mismatches, generate, simple_generate
from tower_eval.tasks.index import index_data
from tower_eval.tasks.prepare import prepare_data
from tower_eval.utils import (
    SETUP_CHANGED_HINT,
    combine_metrics_args,
    file_sha256,
    get_eval_args_given_task,
    handle_subprocess,
    hide_secrets,
    load_json_file,
    parse_dict_arg,
    parse_yaml_config,
    save_to_json,
)


def run_evaluations(configs: dict, available_metrics: dict = available_metrics) -> dict:
    all_scores = defaultdict(lambda: defaultdict(dict))
    logger.remove()
    logger.add(
        sys.stderr,
        colorize=True,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
    )
    config_to_save = hide_secrets(deepcopy(configs))
    eval_output_dir = Path(configs.get("eval_output_dir", None))
    gen_output_dir = Path(configs.get("gen_output_dir", None))
    eval_data_dir = Path(configs.get("eval_data_dir"))
    overwrite_evaluations = configs.get("overwrite_evaluations", False)
    for task in configs.get("tasks"):
        task_results = {}
        task_name = task.get("name")
        subtasks = task.get("subtasks")
        task_metrics = task.get("metrics")
        for task_metric, task_metric_args in task_metrics.items():
            # Use empty dictionary if the arguments is None.
            # This is done to be able to use update function later on.
            task_metric_args = {} if task_metric_args is None else task_metric_args
            instantiated_metric = available_metrics[task_metric]()
            for model in configs.get("models"):
                model_type = model["type"]
                model_name = model["name"]
                for subtask, subtask_args in subtasks.items():
                    logger.opt(colors=True).info(
                        f"Evaluating the results of model <green> {model_name} </green> on task: <yellow> {task_name} </yellow>, subtask: <green> {subtask} </green> with metric: <red> {task_metric} </red>"
                    )
                    subtask_results = {}
                    # Subtasks can overwrite/add some arguments to the metric argument defined on the task level
                    # For example, we should be able to define a specific tokenizer for Chinese only
                    if subtask_args is None:
                        subtask_args = {}
                    subtask_metrics = (
                        subtask_args.get("metrics", {})
                        if subtask_args is not None
                        else {}
                    )

                    # update subtask specific args, if they are specified
                    subtask_metric_args = subtask_metrics.get(task_metric)
                    subtask_metric_args = (
                        {} if not subtask_metric_args else subtask_metric_args
                    )
                    eval_args = combine_metrics_args(
                        task_metric_args, subtask_metric_args
                    )

                    subtask_metrics[task_metric] = eval_args
                    eval_args.update(
                        {k: v for (k, v) in subtask_args.items() if k != "metrics"}
                    )
                    # make paths for source, hyp and ref, given task and subtask parameters
                    # different tasks have different source and reference file types
                    gen_output_path, eval_data_path, eval_output_path, eval_args = (
                        get_eval_args_given_task(
                            eval_args=eval_args,
                            task_name=task_name,
                            subtask=subtask,
                            gen_output_dir=gen_output_dir,
                            eval_data_dir=eval_data_dir,
                            eval_output_dir=eval_output_dir,
                            model_type=model_type,
                            model_name=model_name,
                        )
                    )
                    # Issue: the scores saved in evaluation.json used to be reused even if the generations had
                    # changed since (e.g. generated again with overwrite_generations), so new outputs could get
                    # the scores of the old ones.
                    # Solution: the SHA-256 of the generations is saved in the metadata.json next to the scores,
                    # and saved scores are only reused if the generations still have the same hash. Otherwise
                    # (including evaluations saved by older versions, which have no hash) they are all recomputed.
                    eval_metadata_path = Path(eval_output_path).parent / "metadata.json"
                    scored_generation_sha256 = (
                        load_json_file(eval_metadata_path).get("generation_sha256")
                        if eval_metadata_path.exists()
                        else None
                    )
                    # If the generations were deleted, there is nothing to compare: keep the saved scores.
                    generation_sha256 = (
                        file_sha256(gen_output_path)
                        if Path(gen_output_path).exists()
                        else scored_generation_sha256
                    )
                    metric_score = None
                    if Path(eval_output_path).exists():
                        subtask_results = load_json_file(eval_output_path)
                        if subtask_results and scored_generation_sha256 != generation_sha256:
                            logger.warning(
                                f"The generations in {gen_output_path} changed since the scores in {eval_output_path} "
                                "were computed (or the scores have no record of them), so all the metrics are computed again."
                            )
                            subtask_results = {}
                        metric_score = subtask_results.get(task_metric)
                    # metric_score is None if the output file does't exist or if it doesn't contain the scores of this metric.
                    # In any of those cases we will need to run the metric.
                    if metric_score is None or overwrite_evaluations:
                        metric_result = instantiated_metric.run(
                            hypothesis_path=gen_output_path,
                            gold_data_path=eval_data_path,
                            **eval_args,
                        )
                        subtask_results.update(metric_result)
                    save_to_json(
                        save_location=eval_output_path,
                        data=subtask_results,
                    )
                    # save run metadata to the same path for better experiment tracking
                    save_to_json(
                        save_location=eval_metadata_path,
                        data={**config_to_save, "generation_sha256": generation_sha256},
                    )
            task_results.update({subtask: subtask_results})

        all_scores.update({task_name: task_results})

    return all_scores


def run_data_preparation(config: dict) -> None:
    """
    Function to prepare the test data with the given prompt so it can be directly used for generative LLMs.
    """
    output_dir_root = Path(config.get("output_dir"))
    output_dir_root.mkdir(parents=True, exist_ok=True)
    data_dir = config.get("data_dir", "")
    indexed_data_dir = config.get("index_dir")
    # set random seed for later sampling
    seed = config.get("seed", 42)
    for task in config.get("tasks"):
        seed = task.get("seed", seed)
        task_name = task.get("name")
        # Get reference column name to later save
        prompt_templates = task.get("prompt_templates")
        # get fewshot args
        n_fewshots = task.get("n_fewshots", 0)
        fewshot_retrieval_method = task.get("fewshot_retrieval_method", None)
        fewshot_retrieval_args = task.get("fewshot_retrieval_args", {})
        subtasks = task.get("subtasks")
        for subtask_name, subtask_args in subtasks.items():
            subtask_args = {} if subtask_args is None else subtask_args
            # Set random seed per task, so that we can change it by task, while reproducing everything else, if needeed
            seed = subtask_args.get("seed", seed)
            random.seed(seed)
            np.random.seed(seed)
            # subtask prompt template overwrites task prompt template (e.g., useful for noisy translation)
            prompt_templates = subtask_args.get("prompt_templates", prompt_templates)
            # specific arguments for the subtask's prompts
            prompt_args = subtask_args.get("prompt_args", {})
            # get data paths; we assume a specific directory structure
            test_data_filename = "test.jsonl"
            fewshot_data_filename = "dev.jsonl"
            test_data_path = (
                f"{data_dir}/{task_name}/{subtask_name}/{test_data_filename}"
            )
            datastore_index_path = None
            datastore_data_path = None
            if task.get("n_fewshots", 0) > 0:
                if fewshot_retrieval_method == "similarity":
                    # We have a index path were we store the indexed data. Additionally, we do have the data_path in which
                    # we store the (src, ref) pairs that will be used to retrieve the similar samples based on the indecies obtained from the index file
                    datastore_index_path = (
                        f"{indexed_data_dir}/{task_name}/{subtask_name}"
                    )
                datastore_data_path = (
                    f"{data_dir}/{task_name}/{subtask_name}/{fewshot_data_filename}"
                )
                # overwrite datastore path name if specific path is passed (e.g., we wish to use a different dataset)
                datastore_data_path = subtask_args.get(
                    "datastore_data_path", datastore_data_path
                )
                # overwrite indexed data path name if specific path is passed (e.g., we wish to use a different dataset)
                datastore_index_path = subtask_args.get(
                    "index_dir", datastore_index_path
                )

            prepare_data(
                prompt_templates=prompt_templates,
                prompt_args=prompt_args,
                test_data_path=test_data_path,
                datastore_data_path=datastore_data_path,
                n_fewshots=n_fewshots,
                fewshot_retrieval_method=fewshot_retrieval_method,
                fewshot_retrieval_args=fewshot_retrieval_args,
                task_name=task_name,
                subtask_name=subtask_name,
                datastore_index_path=datastore_index_path,
                output_dir=output_dir_root,
            )


def run_index(config: dict) -> None:
    """
    Function to index the data to be used for the similarity-based retrieval.
    """
    output_dir_root = Path(config.get("output_dir"))
    output_dir_root.mkdir(parents=True, exist_ok=True)
    data_dir = config.get("data_dir", "")

    seed = config.get("seed", 42)
    for task in config.get("tasks"):
        seed = task.get("seed", seed)
        task_name = task.get("name")
        subtasks = task.get("subtasks")
        # whether the data objects are in jsonl format; this requires special handling
        jsonl = task.get("jsonl", False)
        for subtask_name, subtask_args in subtasks.items():
            subtask_args = {} if subtask_args is None else subtask_args
            # get data paths; we assume a specific directory structure, like for generate and evaluate commands
            datastore_filename = "dev.jsonl"
            datastore_path = (
                f"{data_dir}/{task_name}/{subtask_name}/{datastore_filename}"
            )
            datastore_indexed_path = f"{output_dir_root}/{task_name}/{subtask_name}"
            index_data(
                datastore_filename=datastore_path,
                datastore_indexed_path=datastore_indexed_path,
                task_name=task_name,
                subtask_name=subtask_name,
                jsonl=jsonl,
            )


def run_generations(
    configs: dict,
    config_path: str,
    available_models: dict = available_models,
) -> dict:
    logger.remove()
    logger.add(
        sys.stderr,
        colorize=True,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
    )
    models = configs.get("models")
    # Check all the models first, so that a mistake in the last one is not found after running the others.
    invalid_models = [
        f"{model['name']}: {problem}"
        for model in models
        if (problem := check_batch_size(model["type"], model.get("arguments") or {}))
    ]
    if invalid_models:
        logger.error("Nothing was run, because the config is not valid:\n" + "\n".join(invalid_models))
        sys.exit(1)
    # generate() reads the config file again, so it needs the value that can come from the command line.
    overwrite_generations = configs.get("overwrite_generations", False)
    # What failed and why; reported at the end of the run
    failures = []
    setup_changed = False
    for i, model in enumerate(models):
        # Issue: generations made with a different setup were only found after loading the model, and stopped its
        # remaining subtasks with a crash.
        # Solution: find them before loading the model, skip only those subtasks, and report them at the end.
        mismatches = find_setup_mismatches(configs, model)
        setup_changed = setup_changed or bool(mismatches)
        for subtask, mismatch in mismatches.items():
            logger.warning(f"Skipping {subtask} for {model['name']}: its existing generations have a different setup.")
            failures.append(f"{model['name']} on {subtask}: {mismatch}")
        if mismatches and len(mismatches) == sum(len(task["subtasks"]) for task in configs["tasks"]):
            continue
        # We need to handle the VLLM processes with subprocesses
        if model["type"] == "vllm":
            subprocess_args = [
                f"python",
                "-m",
                "tower_eval.tasks.generate",
                "--i",
                f"{str(i)}",
                "--config_path",
                f"{config_path}",
                "--overwrite_generations",
                f"{overwrite_generations}",
            ]
            if mismatches:
                subprocess_args += ["--skip_subtasks", json.dumps(list(mismatches))]
            failure = handle_subprocess(subprocess_args)
            if failure:
                logger.error(
                    f"{model['name']} has run into an error. Double check generations before running evaluations."
                )
                failures.append(f"{model['name']}: it has run into an error, see the messages above.")
        else:
            try:
                # All the models except VLLM can be easily executed without requiring the subprocesses.
                generate(i, config_path, available_models, overwrite_generations, list(mismatches))
            except Exception as e:
                print(e)
                logger.error(
                    f"{model['name']} has run into an error. Double check generations before running evaluations."
                )
                failures.append(f"{model['name']}: it has run into an error, see the messages above.")
    # All the models get the chance to run, but we don't want to evaluate missing or old generations.
    if failures:
        if setup_changed:
            failures.append(SETUP_CHANGED_HINT)
        logger.error(
            "Stopping here, because the generation failed or was skipped for:\n" + "\n".join(failures)
        )
        sys.exit(1)


def command_selector(
    args, available_metrics=available_metrics, available_models=available_models
):
    # Issue: the --overwrite_* flags of the command line were ignored when a config file was given.
    # Solution: they replace the values of the config when it is loaded, so the rest of the code only uses the config.
    # They are None if they are not given; in that case the value of the config is kept.
    overrides = {
        "overwrite_generations": args.overwrite_generations,
        "overwrite_evaluations": args.overwrite_evaluations,
    }
    if args.command == "evaluate":
        # Either read the information from the config file or directly from the commandline
        # NOTE: Only the --overwrite_* flags can be combined with a config file
        if args.config:
            config_args = parse_yaml_config(args.config, **overrides)
            scores = run_evaluations(config_args, available_metrics=available_metrics)
        else:
            paths_scores_correspondence = {o: {} for o in args.eval_output_paths}
            for metric in args.metrics:
                eval_args = args.eval_args.get(metric, {})
                metric = available_metrics[metric](**(eval_args))
                logger.opt(colors=True).info(
                    f"Running metric: <green> {metric.metric_name()} </green>"
                )
                assert (
                    len(args.eval_output_paths)
                    == len(args.eval_data_paths)
                    == len(args.gen_output_paths)
                ), "The number of output directories, raw data paths and generations paths should be the same."
                for output_path, raw_data_path, generations_path in zip(
                    args.eval_output_paths, args.eval_data_paths, args.gen_output_paths
                ):
                    paths_scores_correspondence[output_path].update(
                        metric.run(
                            hypothesis_path=generations_path,
                            gold_data_path=raw_data_path,
                            **eval_args,
                        )
                    )
                    save_to_json(
                        save_location=output_path,
                        data=paths_scores_correspondence[output_path],
                    )
    elif args.command == "index":
        if args.config:
            config_args = parse_yaml_config(args.config)
            run_index(config_args)
    elif args.command == "prepare":
        if args.config:
            config_args = parse_yaml_config(args.config)
            run_data_preparation(config_args)

    elif args.command == "generate":
        if args.config:
            config_args = parse_yaml_config(args.config, **overrides)
            run_generations(
                config_args,
                args.config,
                available_models=available_models,
            )
        else:
            assert (
                len(args.gen_data_paths)
                == len(args.gen_output_paths)
            ), "The number of input, output, and metadata paths should be the same."
            simple_generate(
                input_paths=args.gen_data_paths,
                output_paths=args.gen_output_paths,
                model_path=args.model_path,
                model_type=args.model_type,
                model_args=args.model_args,
                available_models=available_models,
                overwrite_generations=bool(args.overwrite_generations),
            )

    elif args.command == "gen-eval":
        if args.config:
            config_args = parse_yaml_config(args.config, **overrides)
        # make eval and gen config
        configs = {}
        configs["gen_data_dir"] = config_args["gen_data_dir"]
        configs["gen_output_dir"] = config_args["gen_output_dir"]
        configs["eval_data_dir"] = config_args["eval_data_dir"]
        configs["eval_output_dir"] = config_args["eval_output_dir"]
        # Issue: overwrite_evaluations wasn't copied to this config, so it was always False in gen-eval.
        # Solution: copy both overwrite options.
        configs["overwrite_generations"] = config_args.get("overwrite_generations", False)
        configs["overwrite_evaluations"] = config_args.get("overwrite_evaluations", False)
        configs["tasks"] = []
        # create task structure
        for task in config_args.get("tasks"):
            subtask_dict = task["subtasks"]
            task_dict = {"name": task.get("name"), "subtasks": {}}
            for subtask in task.get("subtasks"):
                task_dict["subtasks"][subtask] = {}

                # if we define specific eval args for a given subtask
                if subtask_dict[subtask] is not None:
                    for arg in subtask_dict[subtask]["eval_args"]:
                        task_dict["subtasks"][subtask][arg] = subtask_dict[
                            subtask
                        ]["eval_args"][arg]
                task_dict["metrics"] = task.get("metrics")
            configs["tasks"].append(task_dict)
        # create model structure
        configs["models"] = []
        for model_dict in config_args.get("models"):
            # add hypothesis file to eval config
            model_dict["hypothesis_dir"] = config_args["gen_output_dir"]
            configs["models"].append(model_dict)
        run_generations(
            configs,
            args.config,
            available_models=available_models,
        )
        run_evaluations(configs, available_metrics=available_metrics)
    else:
        logger.error(f"{args.command} is not supported!")


def argument_parser():
    parser = argparse.ArgumentParser(
        description="Calculates the scores of the given hypothesis for the given task",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # CONFIG CLI ARGS
    parser.add_argument(
        "command",
        choices=["index", "prepare", "evaluate", "generate", "gen-eval"],
        help="Determines the command that you want to run."
        "you can prepare the test set so that the sentences are in the format of your prompt (prepare), or"
        "generate and evaluate a generated hypothesis (generate, evaluate, gen-eval).",
    )
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=None,
        required=False,
        help="Path to the yaml file to read all the necessary information from."
        " NOTE: Only --overwrite_evaluations and --overwrite_generations can be combined with a config file; they replace its values.",
    )
    # GENERATE CLI ARGS
    parser.add_argument(
        "--gen_data_paths",
        "-gdp",
        type=Path,
        nargs="+",
        default=None,
        help="Path to the input file(s) for the generation step (the instruction files).",
    )
    parser.add_argument(
        "--gen_output_paths",
        "-gop",
        type=Path,
        nargs="+",
        default=None,
        help="Path to the output file(s) of the generation step.",
    )
    parser.add_argument(
        "--eval_data_paths",
        "-edp",
        type=Path,
        nargs="+",
        default=None,
        help="Path to the input file(s) for the evaluation step (the raw data files in the jsonl format).",
    )
    parser.add_argument(
        "--eval_output_paths",
        "-eop",
        type=Path,
        nargs="+",
        default=None,
        help="Path to the output file(s) of the evaluation step.",
    )
    parser.add_argument(
        "--model_path",
        "-mp",
        type=str,
        default=None,
        help="Path to the model to use for generation.",
    )
    parser.add_argument(
        "--model_type",
        "-mt",
        type=str,
        default=None,
        help="Type of the model to use for generation.",
    )
    parser.add_argument(
        "--model_args",
        "-ma",
        type=parse_dict_arg,
        default=None,
        help="Model arguments dictionary.",
    )
    parser.add_argument(
        "--metrics",
        "-m",
        type=str,
        nargs="+",
        default=None,
        help="Metric to use for evaluating the generation.",
    )
    parser.add_argument(
        "--eval_args",
        "-ea",
        type=parse_dict_arg,
        default={},
        help="Evaluation arguments dictionary.",
    )
    parser.add_argument(
        "--overwrite_evaluations",
        action="store_true",
        default=None,  # not given: keep the value of the config
        help="Flag to overwrite existing evaluations.",
    )
    parser.add_argument(
        "--overwrite_generations",
        action="store_true",
        default=None,  # not given: keep the value of the config
        help="Flag to overwrite existing generations.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = argument_parser()
    command_selector(
        args, available_metrics=available_metrics, available_models=available_models
    )
