# Sequential Sentence Classification with Gemini API

An experimental NLP project investigating whether a prompted large language model can identify the rhetorical function of individual sentences in medical research abstracts. The project compares classification with and without access to the surrounding abstract, using the Gemini API rather than task-specific fine-tuning.

## Task

Given a sentence from a medical abstract, assign exactly one of five discourse labels:

| Label | Function | Illustrative example |
| --- | --- | --- |
| `BACKGROUND` | Research context or motivation | Previous studies have reported inconsistent findings. |
| `OBJECTIVE` | Research aim or hypothesis | This study aimed to evaluate the intervention. |
| `METHODS` | Experimental design or procedure | Participants were randomly assigned to two groups. |
| `RESULTS` | Findings or observations | The intervention group showed greater improvement. |
| `CONCLUSIONS` | Interpretation or implications | Further research is needed to confirm these findings. |

These are synthetic examples of the label definitions, not model predictions or clinical conclusions.

The task follows the five-class scheme of the [PubMed RCT dataset](https://aclanthology.org/I17-2052/). The data preparation notebooks reference PubMed 20k-style files, although the exact dataset version and complete splits are not distributed in this repository.

## Experimental approaches

| Approach | Input per request | Expected output |
| --- | --- | --- |
| Independent sentence classification | One sentence without its surrounding abstract | A single label |
| Abstract-level sequential classification | All sentences of an abstract, ideally numbered in their original order | One numbered label per sentence |

The comparison is intended to investigate whether discourse context and sentence order help the model distinguish rhetorical functions that may be ambiguous when considered in isolation.

The scripts use task-specific prompts with illustrative placeholders; the exploratory notebook `SSC.ipynb` also contains a prompt with ten labelled abstract demonstrations. The original model identifier is `gemini-pro`. The two Python scripts configure a default temperature of 0.0 and maximum output length of 2,048 tokens. These are historical settings, not a guarantee of deterministic responses.

## Repository structure

| File | Purpose |
| --- | --- |
| [SSC.ipynb](SSC.ipynb) | Exploratory prompting, inference and evaluation |
| [Data.ipynb](Data.ipynb) | Text-to-CSV conversion, sampling and evaluation |
| [seperated_sentences/sSSC.py](seperated_sentences/sSSC.py) | Independent sentence classification |
| [seperated_sentences/sData.ipynb](seperated_sentences/sData.ipynb) | Sentence-level data preparation and evaluation |
| [chunk/cSSC.py](chunk/cSSC.py) | Abstract-level classification |
| [chunk/cData.ipynb](chunk/cData.ipynb) | Abstract grouping, sentence numbering and evaluation |

The original directory spelling is retained to match the code.

## Getting started

### Requirements

- Python 3 and Jupyter Notebook
- A Gemini API account and model access
- A labelled medical-abstract corpus in the expected format

Clone the repository:

```bash
git clone https://github.com/phantatbach/Sequence-Classification-Gemini-API.git
cd Sequence-Classification-Gemini-API
```

The existing code imports `google.generativeai` from the legacy `google-generativeai` package, together with pandas, NumPy, tqdm, IPython and scikit-learn.

> **Compatibility notice:** This is a historical research prototype, not a maintained API client. Google recommends migrating to the current [Google GenAI SDK](https://ai.google.dev/gemini-api/docs/migrate) (`google-genai`). Update the client implementation and select a supported model before making new requests. Simply installing the new SDK will not make the legacy scripts compatible.

Use an environment variable or another secure credential mechanism when adapting the code. Do not commit API keys, and review request settings, data permissions, costs and quotas before submitting documents to an external API.

### Input formats

The independent-sentence script expects a CSV with a lowercase `text` column, for example:

```csv
text
This study aimed to compare two approaches.
Participants were assigned to two groups.
```

The abstract-level script expects a capitalised `Text` column containing the complete abstract with its sentences numbered:

```csv
Text
"1. This study aimed to compare two approaches.
2. Participants were assigned to two groups."
```

Gold labels are used for evaluation, not supplied with the target input in the classification scripts. Keep the original abstract and sentence identifiers so that predictions can be aligned with the correct gold labels.

### Original entry points

After adapting the API client, model identifier and request settings, configure the input path in the corresponding script. The original expected filenames are:

| Script | Expected input | Output |
| --- | --- | --- |
| `seperated_sentences/sSSC.py` | `test_5000_6000.csv` | `output.csv` |
| `chunk/cSSC.py` | `test_0000_10.csv` | `output.csv` |

Both scripts resolve filenames relative to the working directory. Run them in separate working directories or rename each output before running the other approach to avoid overwriting results.

The output includes `text` and `prediction` columns. For the abstract-level approach, the prediction column contains the raw model response for the abstract rather than a validated sentence-level label array.

## Evaluation

The notebooks calculate accuracy, weighted F1 and confusion tables. A reliable comparison should use the same held-out sentences in the two conditions, preserve their original order, and expand abstract-level responses into one record per sentence before scoring.

Report response coverage alongside accuracy and F1, including missing predictions, invalid labels and responses with the wrong number of labels. Do not silently remove failed predictions or assume that concatenating CSV files preserves the correct alignment.

## Limitations and reproducibility

- The legacy SDK, model identifier, API key placeholder and local file paths require adaptation before reuse.
- The standalone prompts contain example placeholders rather than fully populated demonstrations.
- The exploratory inference notebook appends each new text to the previous prompt, so context may accumulate across unrelated examples.
- The data notebooks use inconsistent gold-label column names (`gold_type`, `type`, `Label`) and some incomplete or undefined variables.
- The sentence-level script may call `strip()` on a missing response; error handling and response validation are incomplete.
- Evaluation notebooks may drop missing or invalid predictions and align files by row order without checking identifiers. This can bias evaluation.
- API behaviour depends on the selected model and prompt. No verified accuracy or F1 result is claimed here.

The original implementation is preserved for historical reference; the issues above have not been repaired as part of this documentation update.

## References

- Dernoncourt, F., & Lee, J. Y. (2017). [PubMed 200k RCT: a Dataset for Sequential Sentence Classification in Medical Abstracts](https://aclanthology.org/I17-2052/). IJCNLP.
- [Gemini API documentation](https://ai.google.dev/gemini-api/docs)
- [Google GenAI SDK migration guide](https://ai.google.dev/gemini-api/docs/migrate)
