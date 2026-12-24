# tower-eval
Repository for evaluation of LLMs on MT and related tasks. `tower-eval` also supports generation with [`vllm`](https://github.com/vllm-project/vllm), the creation of custom test suites and instructions, and a wrapper for `lm_eval` of [`lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness/tree/master).
If you use this repo, please [cite](#citation) our [work](https://arxiv.org/abs/2402.17733).

## Contents

- [Installation](#installation)
- [Replicating our benchmark](#replicating-our-benchmark)
- [Usage Guide](#usage-guide)
  - [Generation](#run-inference)
  - [Evaluation](#evaluate-outputs)
  - [Generation followed by Evaluation](#run-inference-and-evaluation-consecutively)
  - [Prepare your own test instructions](#preparing-your-own-test-instructions)
- [Using lm-evaluation-harness](#using-lm-evaluation-harness)


## Installation

To install the package first clone the project by:
```sh
git clone https://github.com/deep-spin/tower-eval.git
```

Create a virtual env with (outside the project folder):
```bash
python -m venv tower-eval-env
source tower-eval-env/bin/activate
cd tower-eval
```

To install the project's dependencies, run:

```sh
poetry install
```
>Python 3.10 and Poetry 1.6.1 are known to work; Poetry 1.7.1 is known to **not** work.

## Replicating our benchmark

First, download the test data from our huggingface repository, [TowerEval-Data](https://huggingface.co/datasets/Unbabel/TowerEval-Data-v0.1):

```sh
hf download Unbabel/TowerEval-Data-v0.1 --repo-type dataset --local-dir TowerEval-Data-v0.1
tar -xzf TowerEval-Data-v0.1/data.tar.gz -C TowerEval-Data-v0.1/
```

To replicate the benchmark in the body of our [paper](link), run:

```sh
bash run_paper_benchmark.sh
```
>Note: some slight differences between our reported results are expected.

To run a new model, first write an entry under the `models` key in any of the configs inside `configs/blogpost`:

```yaml
models:
  ...
  - name: <model_name> # folder name to store generations and evaluations
    type: vllm
    arguments:
      model_dir: <path_to_huggingface_model>
      n_gpus: 1
      max_tokens: 1024
      batch_size: -1
```
>Note: the model architecture must be supported by vllm.

For example, if you want to test your model on our 5-shot setting, add the corresponding entry to `configs/tower_paper/5_shot_generic_models.yaml` and run `python -m tower_eval.cli gen-eval --config configs/tower_paper/5_shot_generic_models.yaml`.

More details on general usage in the next section.

## Usage Guide

### Download the test sets from [TowerEval-Data](https://huggingface.co/datasets/Unbabel/TowerEval-Data-v0.1)

Run:

```sh
hf download Unbabel/TowerEval-Data-v0.1 --repo-type dataset --local-dir TowerEval-Data-v0.1
tar -xzf TowerEval-Data-v0.1/data.tar.gz -C TowerEval-Data-v0.1/
```

The test data used by the model for generation will be under `TowerEval-Data-v0.1/data/instructions_data`.
`TowerEval-Data-v0.1/data/raw_data` contains data formatted for evaluation, or the creation of new instructions.

The dataset has the following structure:

```
TowerEval-Data-v0.1
    instructions_data
        prompt_format
            task_1
                subtask_1
                    instructions.txt
                subtask_2
                    ...
    raw_data
      task_1
        subtask_1
          dev.jsonl
          test.jsonl
        subtask_2
          ...
```


<a name="Generation"></a>
### Run inference

Once you have the data ready you can use tower-eval to run inference using the `generate` command:

```bash
python -m tower_eval.cli generate --config <ABSOLUTE_PATH_TO_CONFIG>
```
>We `vllm` for fast inference.

The config is a yaml file, which should have the following format:

```yaml
data_dir: <DATA_DIR>
output_dir: <OUTPUT_DIR>
tasks: 
  - name: <TASK_1>
    subtasks:
      <SUBTASK_1>:
      <SUBTASK_2>:
      <SUBTASK_3>:
      <SUBTASK_4>:
  - name: <TASK_2>
  ...
models:
  - name: <MODEL_NAME>
    type: <MODEL_TYPE>
    arguments:
      model_dir: <PATH_TO_HF_MODEL>
      n_gpus: <N_GPUS>
      max_tokens: 1024
      batch_size: <BSZ>
  - name: <MODEL_2>
  ...
```
>Note: **don't forget the colon when enumerating subtasks.**

The command will, for each model under `models`:
1. Instantiate the model under `PATH_TO_HF_MODEL` with `vllm`, occupying `<N_GPUS>` GPUs, and allowing for at most `<MAX_NEW_TOKENS>` to be generated for each instance.
    1. Set `<BSZ>` -1 let `vllm` handle the list of prompts most efficiently (recommended).
2. Run inference for each `subtask` under each `task`.
    1. `data_dir` should be the parent directory to files containing instructions. For each task and subtask, `data_dir` **must** have the following children: `<TASK>/<SUBTASK>/instructions.txt`. For example, if `data_dir` is `/mnt/data`, then for task X and subtask Y, there should be exist a file `/mnt/data/X/Y/instructions.txt`.
3. Save outputs to `<OUTPUT_DIR>/<TASK>/<SUBTASK>/<MODEL_TYPE>/<MODEL_NAME>/generation.txt` (each line maps to an instance in `instructions.txt`).

Currently available model types are:
`vllm`, `hf`, `seq2seq`, `litellm` (API-based models, e.g. OpenAI, Anthropic and Gemini), and `deepl`, and respective arguments (check [Models section](#ModelsSection)).


The `metadata.json` file next to `generation.txt` stores the config (without API keys and other credentials) and, in `generation_stats`, the statistics of the generation:
- `total_time_seconds`: the time spent generating. It doesn't include loading the model (see `model_load_time_seconds`). For `litellm` and `deepl`, it includes the network time and the waits between retries.
- `lines`, `input_tokens`, `output_tokens`: what was processed in that time. The output tokens of reasoning models include the reasoning.
- `lines_per_second`, `output_tokens_per_second`, `average_output_tokens_per_line`. Models have different tokenizers, so use `lines_per_second` on the same data to compare the speed of different models.
- `truncated_lines`: outputs cut because they reached `max_tokens`.
- `empty_lines`: empty outputs.
- `last_updated`: when the last batch finished (UTC).
- `hardware`: type and number of the GPUs used, and their driver.
- `versions`: versions of Python, tower-eval (and its git commit), and the packages that run the model, e.g. `torch`, `cuda`, `transformers` and `vllm`.
- `batches`: the same counts for each batch; everything above is computed from them.

Values that are not known are `null`, e.g. the tokens for `deepl`.

You can find a sample config file of the generate task in `configs/examples/generate.yaml`.


### Evaluate Outputs
To evaluate outputs, use the following command:

```bash
python -m tower_eval.cli evaluate --config <PATH_TO_CONFIG>
```
The config is a yaml file, which should have the following format:

```yaml
data_dir: <DATA_DIR>
output_dir: <OUTPUT_DIR>
tasks:
  - name: mt
    subtasks:
      <SUBTASK_1>:
      <SUBTASK_2>:
        metrics:
          <METRIC_1>:
          <METRIC_2>:
            <ARG_1>: <SUBTASK_SPECIFIC_ARG>
      <SUBTASK_3>:
    metrics:
      <METRIC_1>:
      <METRIC_2>:
        <ARG_1>: <ARG_1>
models:
  - name: <MODEL_NAME>
    type: <MODEL_TYPE>
```
>Note: **don't forget the colon when enumerating subtasks.**

This command follows roughly the same logic as `generate`: for each model and subtask, it computes a set of `metrics`, storing the output in a `json` file at `<OUTPUT_DIR>/<TASK>/<SUBTASK>/<MODEL_TYPE>/<MODEL_NAME>/evaluation.json`.

`data_dir` should be the parent directory to files containing raw data. For each task and subtask, `data_dir` **must** have the following children: `<TASK>/<SUBTASK>/test.jsonl`. That file must also have the keys that the metric requires (e.g., COMET requires `src` and `ref` keys). The `errant` metric also requires a `test_corpus.m2` file.

`output_dir` should contain a folder called `evaluations`. This script then fetches model generations by replacing `evaluations` with `generations` in `output_dir` — `gen_dir` — and looking for files like `gen_dir/<TASK>/<SUBTASK>/<MODEL_TYPE>/<MODEL_NAME>/generation.txt`.

`metrics` can be set at the level of each task, or subtask. Keep in mind that defining metric arguments for a subtask will override the task-level metric arguments. This is useful for BLEU, for example, where the `tokenizer` argument should be different for chinese and korean.

Currently available metrics are:
`['ter', 'bleu', 'comet', 'comet_kiwi', 'chrf', 'errant', 'f1sequence']`.
For more details on the metrics and their respective arguments check [Metrics section](#MetricsSection).

An example config can be found in `configs/examples/evaluate.yaml`.


### Run inference and evaluation consecutively

You can also run generations and then evaluations automatically. The command is:

```bash
python -m tower_eval.cli gen-eval --config <PATH_TO_CONFIG>
```

The config logic is a combination of `generate` and `evaluate`, with a couple of nuances.
1. Output and data directories should be defined as:

```yaml
gen_data_dir: <GEN_DATA_DIR>
eval_data_dir: <EVAL_DATA_DIR>
gen_output_dir: <GEN_OUTPUT_DIR>
eval_output_dir: <EVAL_OUTPUT_DIR>
```

2. Inside each subtask, you can specify subtask-specific metric arguments as before like so:
```yaml
tasks: 
  - name: <TASK>
    subtasks:
      flores.en-pt:
      flores.en-zh:
        eval_args:
          metrics:
            chrf:
            bleu:
              tokenizer: zh
    metrics:
      <METRIC_1>:
      <METRIC_2>:
        <ARG_1>: <ARG_1>
models:
  - name: <MODEL_NAME>
    type: <MODEL_TYPE>
    arguments:
      ... # same as generate
  - name: <MODEL_2>
  ...
```
An example config can be found in `configs/examples/gen_eval.yaml`.

<a name="ModelsSection"></a>
### Model Arguments
Currently, tower-eval supports the following model types:
- `vllm`, `hf` and `seq2seq`: local models, run with `vllm` or Hugging Face `transformers`.
- `litellm`: API-based models through [LiteLLM](https://docs.litellm.ai/docs/providers): OpenAI, Anthropic, Gemini (on Vertex AI or Google AI Studio), Cohere, any OpenAI-compatible server (e.g. `vllm serve`), and the other providers LiteLLM supports.
- `deepl`: the DeepL translation API. It reads the API key from the `DEEPL_API_KEY` environment variable.

In your config file you need to define the following parameteres:
- `name`: This field is primarily used for defining the output folder, and doesn't impact the underlying model used for inference.
- `type`: This field specifies the model type; one of the types above.
- `arguments`: The additional arguments of the model (eg. the model name, temperature, etc) are defined under this category.
  - `max_tokens`: It determines the maximum number of tokens the model is supposed to generate.
  - `stop_sequences`: list of strings, which, if generated, the model will stop (will not be included in the output).
  - `system_prompt`: **[vllm, hf and litellm only]** the system message sent with each instruction. For `vllm` and `hf`, it is only used when the chat template is applied (`use_chat_template: True`).
  - `use_chat_template`: **[vllm and hf only]** whether to apply the chat template of the model to the instructions. If it is not set, the model has a chat template, and the instructions don't already include it, the generation stops with an error. Set it to `True` to apply the template, or to `False` to send the instructions as they are (e.g., for base models).
  - `do_sample`: **[vllm only]** whether to not perform greedy decoding; false by default. If set to True, temperature is set to 1.0 (can be customized). 
  - `seed`: **[vllm only]** random seed for sampling.
  - `batch_size`: **[all except deepl]** for the local models, the batch size: a positive integer, or -1 to send all the lines at once, which lets `vllm` handle generations most efficiently. For `litellm`, the number of requests sent concurrently (default: 1); keep the rate limits of your provider in mind.
  - `quantization` **[vllm only]** whether to quantize the model. See vllm docs for more information.
  - `vllm_sampling_params`: **[vllm only]** vllm sampling kwargs; see vllm docs for all the arguments you can pass.
  - `output_parser`: **[vllm only]** extracts the answer from outputs wrapped in structural markers, such as `<|START_TEXT|>...<|END_TEXT|>`. Currently only `cohere_command4`: the Command 4 output format of Cohere, used by Command A Plus and North Small Translate (`CohereLabs/North-Small-Translate-1.0`). It uses Cohere's [melody](https://pypi.org/project/cohere-melody/) parser, which vllm also uses. Older Cohere models, such as Aya Expanse and Command R7B, don't need it.

#### LiteLLM models
The `litellm` models accept the following arguments, besides `max_tokens` (default: 1024), `stop_sequences`, `system_prompt` and `batch_size`:
  - `model`: the LiteLLM model name, including the provider prefix; e.g. `openai/gpt-4o-mini`, `anthropic/claude-sonnet-4-5`, `vertex_ai/gemini-2.5-flash` or `gemini/gemini-2.5-flash`. See the [LiteLLM providers page](https://docs.litellm.ai/docs/providers) for the names of each provider.
  - `temperature`: default: `0.0`. Set it to `null` to use the default of the provider, for models that don't accept it (e.g. OpenAI's reasoning models).
  - `top_p`, `frequency_penalty`, `presence_penalty`: only sent if they are set. Not every provider supports all of them: e.g. Anthropic has no penalties, and recent Claude models don't accept `temperature` and `top_p` together.
  - `retry_max_attempts`: the maximum number of attempts per request, the first one included (default: 1). Only transient errors (rate limits, timeouts, connection and server errors) are retried.
  - `retry_min_interval`, `retry_max_interval`, `retry_multiplier`: the minimum (default: 4) and maximum (default: 10) waiting time between attempts, in seconds, and the multiplier of the exponential backoff (default: 1).
  - `completion_args`: a dictionary of extra arguments that are passed as they are to `litellm.completion`; e.g. `api_base` and `api_key` for an OpenAI-compatible server, `vertex_project` and `vertex_location` for Vertex AI, `reasoning_effort` for reasoning models, or `drop_params: True` to let LiteLLM drop the arguments the model doesn't support.

Reasoning models (e.g. Gemini 2.5 Pro, OpenAI's o-series) count their reasoning tokens toward `max_tokens`, so set it high enough: if the model uses all of them before writing the output, the output is empty (tower-eval logs a warning when this happens).

The API keys are read from the environment variables of each provider, e.g. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` (Google AI Studio) or `COHERE_API_KEY`. Vertex AI uses Google's Application Default Credentials (e.g. `gcloud auth application-default login`), and reads the project and region from `VERTEXAI_PROJECT` and `VERTEXAI_LOCATION` (or from `completion_args`).
Example configs can be found in `configs/examples/litellm_gen_eval.yaml` and `configs/examples/vertex_ai_mt.yaml`.

<a name="MetricsSection"></a>
### Metrics
TowerEval currently supports the following metrics: COMET, COMET-Kiwi, BLEU, ChrF, TER, ERRANT (for GEC) and F1-Sequence (for sequence labeling tasks like NER).
Metrics have specific arguments like tokenization, lowercasing, etc... that can be specified in the config file.
#### COMET and COMET-Kiwi:
The arguments that COMET and COMET-Kiwi accept are:
- `batch_size`: The batch size to run the evaluation, default: `16`
- `gpus`: The number of gpus that you want to run COMET on, default: `1`

Each COMET model has its own metric, and they all accept the arguments above. To use another model, use its metric:

| Metric | Model | Needs references |
|---|---|---|
| `comet` | `Unbabel/wmt22-comet-da` | yes |
| `comet_kiwi` | `Unbabel/wmt22-cometkiwi-da` | no |
| `comet_kiwi_23_xxl` | `Unbabel/wmt23-cometkiwi-da-xxl` | no |
| `xcomet_xl` | `Unbabel/XCOMET-XL` | yes |
| `xcomet_xxl` | `Unbabel/XCOMET-XXL` | yes |
| `xcomet_qe_xl` | `Unbabel/XCOMET-XL` | no |
| `xcomet_qe_xxl` | `Unbabel/XCOMET-XXL` | no |

#### BLEU:
TowerEval uses SacreBleu to calculate the BLEU scores of the hypotheses. 
The supported arguments for BLEU are:
- `lowercase`: Whether you want to lowercase the inputs, or not, default: `False`
- `tokenizer`: The tokenizer to apply on the inputs. It can be either of the following values: `[None, "zh", "13a", "char", "intl", "ja-mecab", "ko-mecab"]`. default: `None`

#### ChrF:
TowerEval uses SacreBleu to calculate the ChrF scores of the hypotheses.
The supported arguments for ChrF are:
- `lowercase`: Whether you want to lowercase the inputs, or not, default: `False`

#### TER:
TowerEval calculates the TER scores by calling SacreBLEU.
The supported argumets for TER are:
- `normalized`: Enable character normalization, default: `False`
- `no_punct`: Remove punctuation, default: `False`
- `asian_support`: Enable special treatment of Asian characters, default: `False`
- `case_sensitive`: If `True`, does not lowercase sentences, default: `False`

#### ERRANT:
The scores of the GEC models are calculated by ERRANT.
Since the source of the test sets are useually tokenized and the generative models tend to produce detokenized outputs, you might want to tokenize the hypothesis (or even the reference) before calculating the metric.
So, there are a few arguments that you might want to set for this metric:
- `tokenize_source`: Tokenize the source side of the test set, default: `False`
- `tokenize_hypothesis`: Tokenize the generated hypothesis default: `False`

#### F1-SEQUENCE:
This metric is mainly used for measuring the quality of the sequence tags produced by a sequence tagger like NER and POS-Tagger.
TowerEval uses the python implementation used for CONLL2003 SemEval shared task, and supports multiple formats for the generated hypothesis: 
- `text-tuple-list` (TowerInstruct format), where the output is a list of tuples; the first entry of each tuple is a token, and the second is its corresponding entity category. 
- `jsonl` same as above, but the file is jsonl instead of plain text.
- `xml` where the named entities are marked by XML tags
- `tsv` where each token is in a separate line along with its correspnding tag, separated by a `separator` character. There should be an empty line between the last token of sentence `S` and the first token of sentence `S+1`.
- `text` where each sentence is in a single line, with its tokens and tags separated by `separator` token.

The arguments that can be passed to F1-SEQUENCE are:
- `language`: The language of the hypothesis, mainly used for the tokenization step
- `hypothesis_format`: Determines the format of the hypothesis, and can take either of these values: `xml`, `tsv`, and `text`, default: `xml`
- `tokenize_hypothesis`: Whether you want to tokenize the hypothesis or not, default: `True`
- `default_noent_tag`: the tag to use for the no-entity tags. This is mainly used for the NER task. default: `O`
- `valid_ner_tags`: The list of valid tags for the task. If a token has a tag not listed here, it will be automatically mapped to the `default_noent_tag`.


### Preparing your own test instructions

`tower-eval` also allows you to convert raw data in a ``jsonl`` format into instructions that can be used for generation.
The command is called `prepare`, and works in a similar way to the others:

```bash
python -m tower_eval.cli prepare --config <ABSOLUTE_PATH_TO_CONFIG>
```
First, you **must** have the raw data — a `test.jsonl` file — under the following folder structure:

```
parent_folder
    task_1
        subtask_1
            test.jsonl
            dev.jsonl
        subtask_2
            ...
```

`test.jsonl` must contain keys with the information you will need in the prompts. For example, machine translation data contains source and reference keys (src, ref). `dev.jsonl` is required if you want to create few-shot data. **The files must have these names**.

The output of the command will be:

```
output_dir
    task_1
        subtask_1
            instructions.txt
        subtask_2
            ...
```

The config file must have the following structure:

```yaml
seed: <SEED>
data_dir: <RAW_DATA_DIR>
output_dir: <OUTPUT_DIR>
tasks:
  - name: task_1
    prompt_templates:
      - "<template_1>"
      - "<template_2>"
      ...
    n_fewshots: 0
    fewshot_retrieval_method: random
    fewshot_retrieval_args:
      f_arg_1: <F_ARG_1>
    subtasks:
      subtask_1:
        prompt_args:
          arg_1: <ARG_1>
          arg_2: <ARG_2>
  - name: task_2
    ...
```

- `seed` controls the random state of any sampling operation (e.g., random few-shot sampling, or sampling multiple prompt templates).
- `data_dir` is the path to the `parent_folder` of the raw data (its children should have the aforementioned folder structure).
- `output_dir` is the parent folder of where the data will be saved; the folder structure will be the same as the raw data, except the final file will be called `instructions.txt`.
- task and subtask logic is the same as previous commands.
- `prompt_templates` will be the templates used when creating instructions. If more than one is passed, they are randomly sampled uniformly. More details on the next [subsection](#creating-prompt-templates).
- `n_fewshots` is the number of few-shots the prompt should contain. If this is larger than 0, a `dev.jsonl` must exist, and the next two arguments will be considered.
- `fewshot_retrieval_method` controls how the fewshots are reetrieved for each data instance. Defaults to `random`, which corresponds to random sampling with replacement from `dev.jsonl`. There's a [section](#fewshot-retrieval-methods) on the other options.
- `fewshot_retrieval_args` are arguments for the retrieval methods.


#### Creating prompt templates

We use [jinja2](https://pypi.org/project/Jinja2/) for templating. For example, if your `test.jsonl` file has the following rows:

```json
{"col_1": "Hello", "col_2": "World"}
{"col_1": "Goodbye", "col_2": "Earth"}
```

And your template is:

```
"Please say {{ col_1 }} {{ col_2 }}."
```

The resulting instructions will be:

```
Please say Hello World.
Please say Goodbye Earth.
```

If you want extra arguments to be constant across all instances, and that are not present in the raw data, you can pass in the config:

```yaml
...
      fewshot_retrieval_args:
        arg_1: "politely"
```

Then, if the template is:

```
"Please say {{ col_1 }} {{ col_2 }} {{ arg_1 }}."
```

The output will be:

```
Please say Hello World politely.
Please say Goodbye Earth politely.
```

jinja2 allows for more complex logic, like for loops (which is what we use when there are several few-shot examples), if-else conditions, etc.... Please refer to their documentation for more details.

Our example preapre config (`configs/examples/prepare.yaml`) contains an example to recreate the 0-shot NER data and 5-shot GEC data for TowerInstruct.

#### Fewshot retrieval methods

- `random`: few-shots will be retrieved randomly from the `dev.jsonl` pool.
- `ordered`: few-shots will be retrieved in an ordered fashion from the `dev.jsonl` pool. For exampe, if `n_fewshots` is 2, the first test instance will have the first two dev instances as fewshots, the second will have the third and forth, and so on. If dev is shorter than test, we loop back to the beginning.
- `force_label_balance` can be used for tasks with name `ape` and `gec`. Will force `n_positive` exampes in the prompt that do not require correction.
- `similarity` can be used for MT. Requires an index (docs are WIP). Retrieves the examples whose source is most similar with the test instance's source.


## Using lm-evaluation-harness

`tower-eval` wraps `lm-evaluation-harness`, adapting the `lm_eval` command to our config logic. Please check their docs for a basic understanding of how the original command works. To use the harness, call:

```bash
python -m tower_eval.cli lm_eval --config <PATH_TO_CONFIG>
```

All the arguments to `lm_eval` should be included in the config, which should look something like:

```yaml
output_dir: "test"
harness_args: {
  "--batch_size": "auto",
  "--log_samples": null
}
devices: "1"
tasks: 
  - name: lm_harness
    subtasks:
      xwinograd_pt:
      xwinograd_fr: {
          "--num_fewshot": "5",
        }
models:
  - name: TowerInstruct-7B-v0.1
    path: Unbabel/TowerInstruct-7B-v0.1
```
>Each subtask should be spelled out exactly as expected by the harness.

The crucial argument is `harness_args`. These arguments can be anything that is supported by the CLI of the original `lm_eval`, and they should be written exactly as they would be in the terminal. All keys will be included in the command; `null` values will be ignored. Notice how `model_args` is ommitted; it is filled out by us, given what is written after `path`

Thus, the command above is equivalent to calling the `lm_eval` twice, like:

```bash
CUDA_VISIBLE_DEVICES=1 lm_eval --model vllm  --model_args pretrained=Unbabel/TowerInstruct-7B-v0.1 --model vllm --tasks xwinograd_pt --log_samples --batch_size auto
CUDA_VISIBLE_DEVICES=1 lm_eval --model_args pretrained=Unbabel/TowerInstruct-7B-v0.1 --tasks xwinograd_fr --batch_size auto --log_samples --num_fewshot 5
```
>The `model` argument is set to vllm by default by us.

`output_dir`, `tasks`, and `models` are considered for storage purposes, like in the `evaluate` command.

This command saves the output file of the original `lm_eval` command in a folder called `<output_dir>/<task>/<subtask>/<model_name>`. Evaluation results will be saved in `evaluation.json`, the config will be saved in `metadata.json`, and other files will be saved in this folder if specified.

See `configs/examples/lm_harness.yaml` for an example configuration.


## Citation 

```bibtex
@misc{tower_llm_2024,
      title={Tower: An Open Multilingual Large Language Model for Translation-Related Tasks}, 
      author={Duarte M. Alves and José Pombal and Nuno M. Guerreiro and Pedro H. Martins and João Alves and Amin Farajian and Ben Peters and Ricardo Rei and Patrick Fernandes and Sweta Agrawal and Pierre Colombo and José G. C. de Souza and André F. T. Martins},
      year={2024},
      eprint={2402.17733},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```
