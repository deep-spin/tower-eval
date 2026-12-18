import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterable, List, Union

import lxml
import numpy as np
import spacy
import tqdm
import yaml
from loguru import logger
from lxml import etree
from nltk.tokenize.treebank import TreebankWordDetokenizer
from tenacity import Retrying, stop_after_attempt, wait_random_exponential

PathInput = Union[str, Path]
PATTERN_OPEN_TAG = r"<\s*([\w]+)\s*>\s*"
PATTERN_CLOSE_TAG = r"\s*<\s*\/\s*([\w]+)\s*>"
PATTERN_SHOT_NAME = r"^([0-9]+)[-_]shot.*$"

SPACY_LANGUAGE_TO_MODEL = {
    "en": "en_core_web_sm",
    "de": "de_core_news_sm",
    "fr": "fr_core_news_sm",
    "nl": "nl_core_news_sm",
    "pt": "pt_core_news_sm",
    "ru": "ru_core_news_sm",
    "it": "it_core_news_sm",
    "pl": "pl_core_news_sm",
    "es": "es_core_news_sm",
    "sv": "sv_core_news_sm",
    "zh": "zh_core_web_sm",
    "ko": "ko_core_news_sm",
}


def args_to_dict(args, prefix: str, strip_prefix: bool = False):
    """Filters argparse's `Namespace` into dictionary with arguments
    beginning with the given prefix."""
    prefix += "_"
    d = {}
    for k, v in args.__dict__.items():
        if k.startswith(prefix) or k in ["language", "tokenize", "lowercase"]:
            k = k.replace(prefix, "") if strip_prefix else k
            d[k] = v
    return d


def detokenize(lines: list[str]) -> list[str]:
    detokenizer = TreebankWordDetokenizer()
    detokenized_lines = [detokenizer.detokenize(line.split()) for line in lines]
    return detokenized_lines


def tokenize_spacy(lines: list[str], language, keep_xml=False) -> list[str]:
    spacy_model = SPACY_LANGUAGE_TO_MODEL[language]
    try:
        tokenizer = spacy.load(spacy_model, disable=["tagger", "parser", "ner"])
    except OSError:
        logger.warning(f"Spacy model {spacy_model} not found. Trying to download...")
        download_proc = subprocess.run(
            ["python", "-m", "spacy", "download", spacy_model]
        )
        tokenizer = spacy.load(spacy_model, disable=["tagger", "parser", "ner"])

    tokenized = list(tokenizer.pipe(lines))
    tokenized = [[token.text for token in sentence] for sentence in tokenized]
    output_lines = [" ".join(sentence) for sentence in tokenized]
    if keep_xml:
        output_lines = [
            re.sub(PATTERN_OPEN_TAG, r"<\1>", output_line)
            for output_line in output_lines
        ]
        output_lines = [
            re.sub(PATTERN_CLOSE_TAG, r"</\1>", output_line)
            for output_line in output_lines
        ]
    return output_lines


def parse_yaml_config(config_path, **overrides):
    """
    Reads the config file. The overrides (e.g. values given on the command line) replace the values of the config,
    except the ones that are None, which means that they were not given.
    """
    with open(config_path, "r") as config_file:
        config_data = yaml.safe_load(config_file)
    config_data.update({k: v for k, v in overrides.items() if v is not None})
    return config_data


def get_task_args(args: dict) -> dict:
    source = args.get("source")
    hypothesis = args.get("hypothesis")
    references = args.get("references")

    task_args = {
        "hypothesis": hypothesis,
        "references": references,
    }
    if source:
        task_args.update({"source": source})
    return task_args


def load_json_file(
    file_path: PathInput,
) -> list:
    """
    Function to to load json files.

    :param file_path: either the handler to the file storing the hypotheses.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl_file(
    file_path: PathInput,
) -> list:
    """
    Function to parse error span jsonl files.
    All inputs will be returned as list of dictionaries.

    :param file_path: either the handler to the file storing the hypotheses.
        Must be a jsonl file where each line is a dict which has at least the following keys:
        {"mt": <mt>, "annotations": [{"start": <start>, "end": <end>, "severity": <severity>}, ...]}
    :return:
        -  List of dictionaries
    """
    with open(file_path, "r", encoding="utf-8") as f:
        json_list = list(f)

    return [json.loads(l) for l in json_list]


def list_to_dict(l: list[dict[str, str]]) -> dict[str, list[str]]:
    """
    Assumes lists in dict have the same length.
    """
    d = {}
    for k in l[0].keys():
        d[k] = [d[k] for d in l]
    return d


def dict_to_records(d: dict[str, list[str]]) -> list[dict[str, str]]:
    """
    Assumes lists in dict have the same length.
    """
    records = []
    for i in range(len(list(d.values())[0])):
        records.append({k: v[i] for k, v in d.items()})

    return records


def write_lines(
    path: PathInput,
    lines: Iterable[str],
    escape_newline: bool = False,
    escape_return_char: bool = True,
    verbose: bool = True,
) -> None:
    """Writes lines to a file.

    Lines can be escaped, meaning \n is transformed to \\n.

    Args:
        path: The path to the file.
        lines: The lines to write.
        escape_newline: Whether to escape newlines.
    """
    # make dir, if not exists
    if isinstance(path, str):
        path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out_lines = []
    for i, line in enumerate(lines):
        if escape_return_char:
            if "\r" in line and verbose:
                logger.opt(ansi=True).warning(
                    f"Detected carriage return in line {i + 1} (\\r). This may cause errors downstream. Escaping. This behaviour is the default; you can turn it off with escape_return_char."
                )
            line = line.replace("\r", "\\r")
        if escape_newline:
            if "\n" in line and verbose:
                logger.opt(ansi=True).warning(
                    f"Found new line in line {i + 1} (\\n). This may cause errors downstream. Escaping."
                )
            line = line.replace("\n", "\\n")
        out_lines.append(line)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines((f"{l}\n" for l in out_lines))


def combine_metrics_args(task_metric: dict, subtask_metric: dict) -> dict:
    eval_metric = task_metric.copy()
    for metric_arg, metric_arg_value in subtask_metric.items():
        eval_metric[metric_arg] = metric_arg_value
    return eval_metric


def generate_with_retries(
    retry_function,
    model_args,
    retry_max_attempts=1,
    retry_multiplier=1,
    retry_max_interval=10,
    retry_min_interval=4,
):
    retryer = Retrying(
        stop=stop_after_attempt(retry_max_attempts),
        wait=wait_random_exponential(
            multiplier=retry_multiplier, max=retry_max_interval, min=retry_min_interval
        ),
        reraise=True,
    )
    return retryer(retry_function, **model_args)


def sample_strings_from_list(strings: list[str], num_samples: int) -> list[str]:
    """ """
    return np.random.choice(strings, num_samples).tolist()


def read_lines(path: PathInput, unescape_newline: bool = False) -> List[str]:
    """Reads lines from a file.
    Lines can be unescapped, meaning \\n is transformed to \n.
    Args:
        path: The path to the file.
        unescape_newline: Whether to unescape newlines.
    Returns:
        The lines in the file."""
    # Issue: each line used to be cut with l[:-1], which removed the last character of the last line
    # when the file doesn't end with a newline (e.g. instructions or hypotheses written by other tools).
    # Solution: only remove the newline character, if there is one. (Text mode already turns "\r\n"
    # into "\n". We don't use splitlines(), which also splits on other characters, like U+2028.)
    with open(path, encoding="utf-8") as f:
        lines = [l.removesuffix("\n") for l in f.readlines()]
    if unescape_newline:
        lines = [l.replace("\\n", "\n") for l in lines]
    return lines


def make_dir_if_not_exists(output_file):
    output_dir = os.path.dirname(output_file)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)


def log_response(response: str, step: int, lim: int = 10) -> None:
    """
    Logs the response from the model.
    """
    if step < lim:
        if "<" in response:
            response = response.replace("<", "\\<")
            logger.opt(colors=True).info(
                f"<red> Escaped tags in below response to not throw colorizing error. </red>"
            )
        logger.opt(colors=True).info(f"Response {step}: {response.strip()}")


def load_data_to_records(
    data_path: str,
) -> list[dict[str, str]]:
    """ """
    # prompt data file can either be a jsonl or a csv
    data = load_jsonl_file(data_path)

    return data


def save_to_json(
    save_location: PathInput,
    data: dict,
) -> None:
    """ """
    if isinstance(save_location, str):
        save_location = Path(save_location)
    save_location.parent.mkdir(parents=True, exist_ok=True)
    with open(save_location, "w") as output_path:
        json.dump(data, output_path, indent=4)


def file_sha256(path: PathInput) -> str:
    """SHA-256 of the content of a file, used to tell whether a file changed."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


# Model arguments that don't change what the model generates. They are left out of the generation setup, so
# changing them (e.g. a smaller batch size on another GPU) doesn't prevent resuming or reusing a generation.
# The api_key is also left out, so that it isn't printed when the setups are compared.
SETUP_INDEPENDENT_MODEL_ARGS = {
    "api_key",
    "batch_size",
    "gpu_memory_utilization",
    "n_gpus",
    "retry_max_attempts",
    "retry_max_interval",
    "retry_min_interval",
    "retry_multiplier",
}


def _remove_setup_independent_args(args: dict) -> dict:
    """Also looks into nested arguments (e.g. the completion_args of the litellm models)."""
    return {
        k: _remove_setup_independent_args(v) if isinstance(v, dict) else v
        for k, v in args.items()
        if k not in SETUP_INDEPENDENT_MODEL_ARGS
    }


def get_generation_setup(model_args: dict, input_file: PathInput) -> dict:
    """
    What determines the outputs of a generation: the arguments of the model (including its path) and the instructions.
    Stored in the metadata of the generation, to check that resuming or reusing it uses the same setup.
    """
    setup = {
        "model_arguments": _remove_setup_independent_args(model_args),
        "instructions_sha256": file_sha256(input_file),
    }
    # This setup is compared with the one read from metadata.json. Saving to JSON changes some values (e.g. the key
    # 5 becomes "5"), so identical setups could look different. Converting to JSON and back applies the same changes.
    return json.loads(json.dumps(setup))


SETUP_CHANGED_HINT = (
    "Set overwrite_generations to generate again with the current setup, or use a different model name to keep both."
)


def describe_setup_changes(previous_setup: dict, current_setup: dict, output_file: PathInput) -> str:
    """Explains how the setup of an existing generation differs from the current one. Empty if they are the same."""
    if previous_setup == current_setup:
        return ""
    changes = []
    if previous_setup.get("instructions_sha256") != current_setup.get("instructions_sha256"):
        changes.append("the instructions file changed")
    previous_args = previous_setup.get("model_arguments", {})
    current_args = current_setup.get("model_arguments", {})
    for arg in sorted(set(previous_args) | set(current_args)):
        previous_value, current_value = previous_args.get(arg, "<not set>"), current_args.get(arg, "<not set>")
        if previous_value != current_value:
            changes.append(f"model argument {arg}: {previous_value} -> {current_value}")
    return (
        f"{output_file} was generated with a different setup than the current one:\n  - "
        + "\n  - ".join(changes)
    )


def check_existing_generation(
    output_file: PathInput, metadata_file: PathInput, model_args: dict, input_file: PathInput
) -> str:
    """
    Checks, without loading the model, whether an existing generation can be resumed or reused.
    Returns the explanation if it was made with a different setup, and an empty string otherwise.
    """
    if not all(Path(path).exists() for path in (output_file, metadata_file, input_file)):
        return ""
    previous_setup = load_json_file(metadata_file).get("generation_setup")
    if previous_setup is None or Path(output_file).stat().st_size == 0:
        return ""
    return describe_setup_changes(previous_setup, get_generation_setup(model_args, input_file), output_file)


def get_sacrebleu_segment_scores(
    hypotheses: list[str],
    references,
    method,
) -> list[float]:
    """ """
    segment_scores = []
    for h, r in zip(hypotheses, references):
        segment_score = method.sentence_score(h, r)
        segment_scores.append(segment_score.score)
    return segment_scores


def get_eval_args_given_task(
    eval_args: Dict[str, str],
    task_name: str,
    subtask: str,
    gen_output_dir: Path,
    eval_data_dir: Path,
    eval_output_dir: Path,
    model_type: str,
    model_name: str,
) -> Dict[str, str]:
    """ """
    if task_name == "gec":
        eval_args["references_m2"] = eval_data_dir / task_name / subtask / "test_corpus.m2"
    gen_output_path = (
        gen_output_dir
        / task_name
        / subtask
        / model_type
        / model_name
        / "generation.txt"
    )

    eval_output_path = (
        eval_output_dir
        / task_name
        / subtask
        / model_type
        / model_name
        / "evaluation.json"
    )

    eval_data_path = eval_data_dir / task_name / subtask / "test.jsonl"
    # add language argument to eval_args as it is needed in some metrics
    lp = subtask.split(".")[1]
    src_lang, trg_lang = get_langs(lp)
    eval_args["lp"] = {"src_lang": src_lang, "trg_lang": trg_lang}

    return gen_output_path, eval_data_path, eval_output_path, eval_args


def text_to_label(
    text: str,
    text_type: str,
    label_space: List[str] = None,
    return_is_random: bool = False,
) -> int:
    is_random = False
    if text_type == "categorical":
        label = int(text.strip())
        is_random = False
    # if hypothesis is text
    elif text_type == "text":
        label = np.random.randint(len(label_space))
        is_random = True
        for l in label_space:
            if re.search(l, text, re.IGNORECASE) is not None:
                label = label_space.index(l)
                is_random = False
                break
    if return_is_random:
        return label, is_random
    else:
        return label


def handle_subprocess(subprocess_args: List[str], check_output: bool = False):
    output = 1
    if check_output:
        process = subprocess.Popen(
            subprocess_args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        output = ""

        # Read and print the output in real-time
        for line in iter(process.stdout.readline, ""):
            print(line, end="")  # Print each line as it's received
            output += line  # Append each line to the output variable
    else:
        try:
            process = subprocess.Popen(subprocess_args)
            while process.poll() is None:
                time.sleep(1)
            logger.info("Generation process has finished.")
            output = process.returncode
        except KeyboardInterrupt:
            process.terminate()
    return output


def tokenize_text(references, tokenizer):
    tokenized_prompts = []
    logger.info(f"Tokenizing text...")
    for reference in tqdm.tqdm(references):
        tokenized_prompts.append(tokenizer.encode(reference))
    return tokenized_prompts


def get_langs(lp):
    # TODO: This has to be updated to account for more languages
    valid_langs = [
        "ar",
        "ar-eg",
        "ar-sa",
        "bg",
        "bg-bg",
        "bn",
        "bn-in",
        "ca",
        "ca-es",
        "cs",
        "cs-cz",
        "da",
        "da-da",
        "da-dk",
        "de",
        "de-de",
        "el",
        "el-gr",
        "en-us",
        "en-gb",
        "en-uk",
        "en",
        "es-latam",
        "es-ca",
        "es-mx",
        "es",
        "et",
        "et-ee",
        "fa",
        "fa-ir",
        "fi",
        "fi-fi",
        "fil",
        "fil-ph",
        "fr",
        "fr-ca",
        "fr-fr",
        "ga",
        "gl",
        "gr",
        "gu",
        "gu-in",
        "he",
        "he-il",
        "hi",
        "hi-in",
        "hr",
        "hr-hr",
        "hu",
        "hu-hu",
        "id",
        "id-id",
        "is",
        "is-is",
        "it",
        "it-it",
        "ja",
        "ja-jp",
        "kn",
        "kn-in",
        "ko",
        "ko-ko",
        "ko-kr",
        "lt",
        "lt-lt",
        "lv",
        "lv-lv",
        "ml",
        "ml-in",
        "mr",
        "mr-in",
        "mt",
        "nl",
        "nl-nl",
        "no",
        "no-no",
        "pa",
        "pa-in",
        "pl",
        "pl-pl",
        "pt-br",
        "pt",
        "pt-pt",
        "ro",
        "ro-ro",
        "ru",
        "ru-ru",
        "sk",
        "sk-sk",
        "sl",
        "sl-si",
        "sr",
        "sr-rs",
        "sv",
        "sv-se",
        "sw-ke",
        "sw-tz",
        "ta",
        "ta-in",
        "te",
        "te-in",
        "th",
        "th-th",
        "tr",
        "tr-tr",
        "uk",
        "uk-ua",
        "ur",
        "ur-pk",
        "vi",
        "vi-vn",
        "zh-CN",
        "zh-cn",
        "zh-TW",
        "zh-tw",
        "zh",
        "zu",
        "zu-za"
    ]
    lang_pattern = "|".join(valid_langs)
    lp_pattern = rf"^({lang_pattern})-({lang_pattern})$"
    match = re.match(lp_pattern, lp)
    if match:
        # We have a language pair, so both src_lang and trg_lang will be extracted from lp
        src_lang = match.group(1)
        trg_lang = match.group(2)
        return src_lang, trg_lang
    elif lp in valid_langs:
        # the task is monolingual, hence we only have one language. So, we set the src_lang only. trg_lang will be set to None
        src_lang = lp
        trg_lang = None
        return src_lang, trg_lang
    return None, None


def add_average_generation_time(
    input_file: str, metadata_file: str, language: str, mode: str = "lps"
):
    """
    Given the generation file, the metadata file and the mode it calculates the time to generate the outputs.
    Depending on the mode, it can be either the lines-per-second (lps) or words-per-second (wps)

    Args:
        input_file (str): The generation file
        metadata_file (str): The metadata file that contains the generation_time which is a list
        mode (str, optional): The mode for calculating the time. It can be either the lines-per-second (lps) or words-per-second (wps). Defaults to "lps".
    """
    lines = read_lines(input_file)
    metadata = load_json_file(metadata_file)
    generation_time = metadata.get("generation_time")
    if generation_time:
        total_time = sum(generation_time)
        if mode == "lps":
            average_time = len(lines) / total_time
        # TODO: Add the support of wps mode
    else:
        logger.error(
            f"The generation_time information doesn't exist in the {metadata_file}. We are going to set the average generation time to -1."
        )
        average_time = -1
    metadata[f"generation_time_average ({mode})"] = average_time
    save_to_json(metadata_file, metadata)


def parse_dict_arg(arg):
    try:
        # Safely evaluate the string as a Python expression
        parsed = ast.literal_eval(arg)
        if isinstance(parsed, dict):
            return parsed
        else:
            raise argparse.ArgumentTypeError("Argument is not a valid dictionary")
    except (ValueError, SyntaxError):
        raise argparse.ArgumentTypeError("Argument is not a valid dictionary")


def write_jsonl(path, data):
    with open(path, "w") as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def match_xml(string_1: lxml.etree._Element, string_2: lxml.etree._Element):
    if string_1.tag != string_2.tag:
        return False

    string_1 = list(string_1.iterchildren())
    string_2 = list(string_2.iterchildren())

    if len(string_1) != len(string_2):
        return False

    for s1, s2 in zip(string_1, string_2):
        if not match_xml(s1, s2):
            return False
    return True


def split_by_xml_tags(string: str):
    try:
        root = etree.fromstring(f"<root>{string}</root>")
        parts = []

        for element in root.iter():
            if element.tag == "root":
                if element.text:
                    parts.append(element.text)
                continue

            if element.text:
                parts.append(element.text)
            if element.tail:
                parts.append(element.tail)

        return [p.strip() for p in parts if p.strip()]
    except etree.XMLSyntaxError:
        return [string]


def split_pairs_by_xml_tags(string1: str, string2: str):
    try:
        string1_xml = etree.fromstring(f"<root>{string1}</root>")
        string2_xml = etree.fromstring(f"<root>{string2}</root>")
        if not match_xml(string1_xml, string2_xml):
            return (None, None)

        string1_segmented = split_by_xml_tags(string1)
        string2_segmented = split_by_xml_tags(string2)
        string1_segmented = [seg for seg in string1_segmented if seg is not None]
        string2_segmented = [seg for seg in string2_segmented if seg is not None]

        if len(string1_segmented) == len(string2_segmented):
            return (string1_segmented, string2_segmented)
    except:
        pass

    return (None, None)

def prepare_xml_markup_pairs(hypotheses, references):
    hypothesis_segmented, references_segmented = [], []
    non_matching_indices = []
    current_index = 0
    for hyp, ref in zip(hypotheses, references):
        hs, rs = split_pairs_by_xml_tags(hyp, ref)
        if hs and rs:
            hypothesis_segmented.extend(hs)
            references_segmented.extend(rs)
            current_index += len(hs)
        else:
            non_matching_indices.append(current_index)
            current_index += 1
    return hypothesis_segmented, references_segmented, non_matching_indices
