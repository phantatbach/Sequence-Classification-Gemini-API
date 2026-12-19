# Sequential Sentence Classification with Gemini API

An NLP research project investigating whether contextual information from medical
abstracts improves prompted classification of sentence-level rhetorical functions.
It compares independent sentence classification with abstract-level sequential
classification using the Gemini API, without fine-tuning a model.

## Task

Each sentence receives exactly one discourse label:

| Label | Function |
| --- | --- |
| BACKGROUND | Research context or motivation |
| OBJECTIVE | Research aim or hypothesis |
| METHODS | Experimental design or procedure |
| RESULTS | Findings or observations |
| CONCLUSIONS | Interpretation or implications |

The task follows the five-class scheme of the [PubMed RCT dataset](https://aclanthology.org/I17-2052/).
The original notebooks reference PubMed 20k-style files; the dataset is not
included in this repository.

## Experimental conditions

| Mode | Input per request | Output |
| --- | --- | --- |
| `sentence` | One isolated sentence, with local ID 1 | One label |
| `abstract` | All original sentences in an abstract, numbered in order | One label per sentence |

Both conditions use the same label definitions, the same source sentence IDs and
a JSON response schema. The isolated condition does not expose the sentence's
original position or surrounding text. The model receives no target gold labels.

The default is zero-shot prompting. Optionally provide a separate labelled
demonstration CSV via `--examples` (e.g. ten training abstracts, in the spirit of
the original few-shot notebook); the same demonstration sentences are presented
individually or in grouped abstracts for the respective conditions. The code
rejects exact abstract-ID and text overlap with the target sample.

## Installation

Python 3.10+ and access to a Gemini API model that supports structured JSON
output are required. The implementation uses the official `google-genai` SDK,
not the retired `google.generativeai` interface.

```bash
git clone https://github.com/phantatbach/Sequence-Classification-Gemini-API.git
cd Sequence-Classification-Gemini-API
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

### API key security

Create or manage your key in [Google AI Studio](https://aistudio.google.com/apikey).
Provide it **only through the `GEMINI_API_KEY` environment variable**. Do not
put it in Python files, notebooks, README, CSVs, command arguments or Git.

For example, in a Bash terminal, use a hidden prompt (the value itself is not
typed into shell history or displayed):

```bash
read -rsp 'Gemini API key: ' GEMINI_API_KEY
export GEMINI_API_KEY
echo
```

Set `GEMINI_MODEL` to an available model ID from the
[Gemini model list](https://ai.google.dev/gemini-api/docs/models), or pass that
model ID with `--model`. No historical or potentially unavailable model is
hard-coded. Use the same model for both input conditions.

The API key is not accepted as a CLI argument, printed, included in prompts,
or saved in result files. The SDK uses it for request authentication.
HTTP debug logging is disabled by the application; raw SDK exceptions and
raw responses are not persisted. `.gitignore` excludes local environment
files, typical credential files, data and results. The blank `.env.example`
is a template only; the application does not automatically load it.
If a key has ever been committed, revoke/rotate it immediately — adding
a Git ignore rule cannot remove previously committed secrets.

Do not submit private patient information or data that you lack permission to
send to an external API. Real classification requests may incur costs;
use a small `--limit-abstracts` for a first run and review quota/billing settings.

## Usage

### 1. Prepare data

The original PubMed-style format uses an abstract ID header and one
tab-separated gold label/text pair per sentence. Convert the original file
without re-segmenting sentences:

```bash
python ssc_data.py --input data/test.txt --output data/test.csv
```

Canonical CSV structure:

```csv
abstract_id,sentence_id,text,gold_label
example-1,1,This study aimed to compare two approaches.,OBJECTIVE
example-1,2,Participants were assigned to two groups.,METHODS
```

These rows are synthetic examples. `sentence_id` is one-based and consecutive
within each abstract. Gold labels may be omitted for unlabelled inference.
For labelled data the aliases `gold_type`, `type` and `label` are recognised.
Old CSVs without both IDs must be rebuilt from the original abstracts: row order
alone cannot reconstruct evaluation alignment reliably.

### 2. Run the two conditions

With `GEMINI_API_KEY` and `GEMINI_MODEL` set privately:

```bash
python classify.py --input data/test.csv --output results/sentence.csv --mode sentence --limit-abstracts 5
python classify.py --input data/test.csv --output results/abstract.csv --mode abstract --limit-abstracts 5
```

Remove `--limit-abstracts` for a full run. Use the exact same limit for both
conditions and their evaluation. For a few-shot experiment, prepare a separate
training demonstration CSV and add `--examples data/demonstrations.csv` to both
commands. The optional demonstration file should contain only the examples
you intend to include in every request.

| CLI argument | Default |
| --- | --- |
| `--mode` | sentence |
| `--model` | GEMINI_MODEL environment variable |
| `--examples` | None (zero-shot) |
| `--limit-abstracts` | All abstracts |
| `--temperature` | 0.0 |
| `--max-output-tokens` | 2048 |
| `--timeout-ms` | 60000 |
| `--retries` | 1 additional attempt for recognised transient HTTP errors |
| `--delay` | 0 seconds |

The original scripts `seperated_sentences/sSSC.py` and `chunk/cSSC.py` remain
compatibility entry points with their respective mode defaults. Both use a
fresh prompt per request, schema-constrained output and local ID validation.
Invalid, missing, duplicate or extra labels cause the entire request's rows
to be marked as failed, rather than fabricating labels. Authentication and
model/configuration errors stop further requests. Safety settings are left
at the API defaults.

The output has one row per sentence, regardless of condition:

| Column | Meaning |
| --- | --- |
| abstract_id, sentence_id | Original source identifiers |
| prediction | One of the five labels, or blank for failures |
| status | ok, invalid_response, empty_response, api_error, a sanitised HTTP status, or not_attempted |
| mode, model | Experiment configuration |

The script writes results incrementally and refuses to overwrite an existing
file. On interruption, completed rows remain available; use a fresh filename
for another run. Automatic resume is not implemented.

### 3. Evaluate on all target sentences

```bash
python evaluate.py --gold data/test.csv --predictions results/sentence.csv --limit-abstracts 5 --output results/sentence_metrics.json
python evaluate.py --gold data/test.csv --predictions results/abstract.csv --limit-abstracts 5 --output results/abstract_metrics.json
```

Evaluation joins by the two IDs, not CSV row number. Duplicate and unknown IDs
are rejected. Invalid and missing predictions are counted as errors in the main
metrics, rather than silently removed.

The report includes accuracy, macro-F1, weighted-F1, valid response coverage,
valid-only accuracy (secondary), status counts and a confusion matrix with
an explicit invalid/missing prediction column.

## Repository structure

| File | Purpose |
| --- | --- |
| [ssc_data.py](ssc_data.py) | PubMed conversion, schema validation and grouping |
| [classify.py](classify.py) | Secure API client, prompting, response validation and result export |
| [evaluate.py](evaluate.py) | ID-based evaluation including failures |
| [SSC.ipynb](SSC.ipynb) | Notebook entry point for both conditions |
| [Data.ipynb](Data.ipynb) | Notebook entry point for data preparation |
| [seperated_sentences/](seperated_sentences/) | Original independent-classification entry points |
| [chunk/](chunk/) | Original abstract-context entry points |
| `.env.example`, `.gitignore` | Credential and local-file protection |
| `tests/` | Offline regression tests |

## Testing

```bash
python -m unittest discover -s tests -v
```

Tests validate dataset conversion, sentence alignment, isolated prompts,
structured response validation, complete-data scoring and credential/error
handling. One test exercises the actual Google GenAI SDK against an in-process
HTTP mock with a synthetic credential, so no real Gemini request or billing
occurs. The real model's performance and availability have not been tested.

## Limitations

- Model responses may vary even at temperature 0. Response validation checks
  format and alignment, not whether the labels are linguistically correct.
- The two input conditions differ in context and the number of predictions
  requested per call; this is a comparison of prompting conditions, not
  a causal isolation of context alone.
- Exact text overlap checks do not detect near duplicates; demonstrations
  must be selected independently of the test set.
- Record model IDs, prompt settings and dataset splits for reproducibility.
  There are no verified performance scores for the revised implementation.

## References

- Dernoncourt, F., & Lee, J. Y. (2017). [PubMed 200k RCT: a Dataset for Sequential Sentence Classification in Medical Abstracts](https://aclanthology.org/I17-2052/). IJCNLP.
- [Gemini API documentation](https://ai.google.dev/gemini-api/docs)
- [Google GenAI SDK migration guide](https://ai.google.dev/gemini-api/docs/migrate)
