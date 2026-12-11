# Model card: fakenews-classifier v3

A headline classifier that scores how much an English news headline resembles the fake-news
headlines of the ISOT dataset. **It is not a fact checker.** It never looks at whether a claim is
true, and it fails on other sources and topics (see "Out-of-domain results").

| | |
|---|---|
| Model | `fakenews-classifier` version 3 (MLflow registry alias `champion`) |
| Weights | Not published yet. `uv run poe train` + `poe release package` + `poe merge` produce `outputs/merged/v3` (merged weights + `model_metadata.json`, 954 MB) |
| Base model | [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) (Apache-2.0), with a 2-class sequence-classification head |
| Fine-tuning | QLoRA: base in 4-bit NF4 with double quantization; LoRA r=16, alpha=32, dropout 0.05 on all attention and MLP projections, plus the new score head (8.8 M trainable parameters) |
| Served as | LoRA merged into the dequantized NF4 weights, 16-bit safetensors (954 MB), run on CPU in fp32 |
| Output | `p_fake`, a temperature-calibrated probability (T = 1.92), and `label` = fake if `p_fake` ≥ 0.5 |
| Input | One headline, up to 1,000 characters; the model reads the first 64 tokens |
| Code | This repository, training commit `406a7ed`; data version `3a1d954d43f7` |
| License | Code MIT. Weights follow the base model's Apache-2.0. The training data are research datasets: check their terms before commercial use. |

## Intended use

- Demonstrating an end-to-end ML system: leak-free evaluation, QLoRA fine-tuning, calibrated
  serving, monitoring.
- Research and teaching on shortcut learning and distribution shift in fake-news classifiers.
- Scoring headlines that resemble the training data (US politics and world news, 2015-2018) as a
  "looks like ISOT fake news" signal, with a person deciding what to do with it.

## Out-of-scope uses

- Moderating, ranking, labelling or removing real content without human review.
- Judging whether a claim is true. The model learned what fake **headlines from specific 2016-17
  websites** look like, not how to check facts.
- Any source, topic, period or language unlike the training data: entertainment, health, science,
  non-US news, recent events, non-English text. On GossipCop, macro F1 is below a majority-class
  guess (table below).
- Decisions about people or publishers.

## Training data

[ISOT Fake and Real News](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset):
true headlines are Reuters articles; fake headlines come from sites flagged by PolitiFact and
Wikipedia, 2015-2018. Full details in [`reports/data_card.md`](reports/data_card.md).

- **Titles only.** Article bodies and the `subject` column were dropped because they leak the label
  (99% of true bodies contain a "(Reuters)" byline; subjects never overlap between classes).
- **Deduplicated** on a normalized title before splitting: 6,178 of 44,898 removed, so no title
  appears in two splits.
- **Random split:** 27,104 train / 5,808 val / 5,808 test, 46.2% fake.
- **Style augmentation:** half of the training titles are shown in a style-neutralized form each
  epoch (lowercased, ASCII punctuation, no "[Video]" or "BREAKING" tags). Checkpoints are chosen
  on style-neutral validation titles. Without both, the model learns capital letters instead of
  content: a 1.5B model trained without augmentation and selected on raw validation titles scores
  0.999 on the raw test set and 0.358 on style-neutral titles.

## Evaluation

Macro F1 with 95% bootstrap confidence intervals. Source: [`reports/leaderboard.md`](reports/leaderboard.md)
(MLflow run `16b4270f`), calibration from `model_metadata.json`.

| Test set | Titles | Macro F1 | ECE after calibration | Best baseline (macro F1) |
|---|---:|---:|---:|---|
| ISOT test, random split | 5,808 | 0.998 [0.997, 0.999] | 0.004 | TF-IDF word cased 0.991 |
| ISOT test, style-neutralized | 5,808 | **0.975** [0.970, 0.979] | 0.013 | TF-IDF word uncased 0.938 |
| PolitiFact (FakeNewsNet), out-of-domain | 981 | 0.611 | 0.331 | TF-IDF char 0.697 |
| GossipCop (FakeNewsNet), out-of-domain | 20,610 | 0.299 | 0.661 | ALL-CAPS regex 0.476 (majority class 0.435) |

The style-neutralized test set is the headline number: it removes capital letters, tags and curly
quotes, the cues that let a regular expression reach 0.872 on the raw test set.

The larger sibling (Qwen2.5-1.5B, registry v4) scores 0.981 style-neutral and 0.944 on a temporal
split (train on older days, test on the newest); it is not served because it took ~1.3 s per
headline on a 2-vCPU host ([decision 003](docs/decisions/003-serve-0.5b-on-fargate.md)).

### Out-of-domain results and known failure

On PolitiFact and GossipCop the model is both inaccurate and overconfident. When replayed through
the API, it labelled 69% of PolitiFact titles and 86% of GossipCop titles as fake, while 44% and
25% are ([decision 004](docs/decisions/004-monitoring.md)). The ISOT fake class is a handful of
specific websites, so the model learns their topics and phrasing; a gossip headline about a
celebrity looks more like those sites than like Reuters. Calibration does not fix this: temperature
scaling halves the out-of-domain log loss but barely moves ECE (0.35 to 0.33 on PolitiFact).
The deployed service monitors this with drift checks and alerts.

## Biases and limitations

- **Source, not truth.** "Fake" here means "written like the 2016-17 sites in ISOT". A true story
  from such a site, or a false one in Reuters style, will be misclassified.
- **Topic and period.** US politics around the 2016 election dominates. Names and events after 2018
  are unknown to the fine-tuning data.
- **Style cues.** Augmentation reduces but does not remove reliance on style: the style drop (raw
  minus style-neutral macro F1) is 0.024.
- **Political balance** was not measured: fake and true titles may differ in which politicians and
  parties they mention, and the model may have learned those associations.
- **English only**, headlines only, 64 tokens.

## Environmental cost

All training ran on one laptop GPU (NVIDIA RTX 5070 Laptop, 8 GB). This model trained for 21
minutes using 1.1 GB of GPU memory. All QLoRA runs in the project, including pilots and the
1.5B models, took 1.7 GPU-hours. At the GPU's maximum of roughly 100 W that is at most about
0.2 kWh (an upper bound, not a measurement).

## How to use

```python
from fakenews.inference.loading import load_predictor

predictor = load_predictor("outputs/merged/v3", device="cpu")  # folder with the weights + metadata
predictor.predict_one("Senate passes bipartisan infrastructure bill after weeks of talks")
# Prediction(label='true', p_fake=0.0..., truncated=False, model_version='3', latency_ms=...)
```

Or run the API: see the [README](README.md#quick-start). The weights alone, without this
repository's `Predictor`, give uncalibrated logits: apply `temperature` and `threshold` from
`model_metadata.json`, and clean titles the same way (Unicode NFKC, collapsed whitespace).
