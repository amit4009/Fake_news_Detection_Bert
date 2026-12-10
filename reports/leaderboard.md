# Leaderboard

_Generated from MLflow runs on data version `3a1d954d43f7`. Do not edit by hand. Regenerate with `uv run poe baselines`._

Macro F1 is the main metric; accuracy is not shown because the temporal test set is only ~11% fake. 95% bootstrap confidence intervals in brackets. *Style drop* is test minus style-neutral macro F1: how much a model relies on capitals, tags and curly quotes. ECE is expected calibration error (lower is better).

## Random split

| Model | Test macro F1 | Style-neutral F1 | Style drop | PolitiFact F1 | GossipCop F1 | Test PR-AUC | Test ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qlora_qwen2.5-1.5b_aug0.5` | 0.999 [0.998, 1.000] | 0.981 | 0.018 | 0.588 | 0.298 | 1.000 | 0.001 |
| `qlora_qwen2.5-0.5b_aug0.5` | 0.998 [0.997, 0.999] | 0.975 | 0.024 | 0.611 | 0.299 | 1.000 | 0.001 |
| `tfidf_word_uncased` | 0.953 [0.948, 0.959] | 0.938 | 0.015 | 0.635 | 0.379 | 0.990 | 0.044 |
| `tfidf_char` | 0.973 [0.969, 0.977] | 0.867 | 0.106 | 0.697 | 0.462 | 0.997 | 0.034 |
| `qlora_qwen2.5-1.5b_selraw` | 0.999 [0.998, 1.000] | 0.358 | 0.641 | 0.579 | 0.369 | 1.000 | 0.001 |
| `tfidf_word_cased` | 0.991 [0.988, 0.993] | 0.357 | 0.633 | 0.639 | 0.452 | 1.000 | 0.024 |
| `majority` | 0.350 [0.344, 0.355] | 0.350 | 0.000 | 0.361 | 0.435 | 0.462 | 0.462 |
| `regex_caps` | 0.872 [0.863, 0.880] | 0.350 | 0.522 | 0.616 | 0.476 | 0.843 | 0.124 |

## Temporal split

| Model | Test macro F1 | Style-neutral F1 | Style drop | PolitiFact F1 | GossipCop F1 | Test PR-AUC | Test ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qlora_qwen2.5-1.5b_aug0.5` | 0.994 [0.990, 0.997] | 0.944 | 0.050 | 0.568 | 0.304 | 1.000 | 0.002 |
| `tfidf_word_uncased` | 0.904 [0.891, 0.916] | 0.898 | 0.006 | 0.620 | 0.333 | 0.957 | 0.108 |
| `tfidf_char` | 0.945 [0.934, 0.953] | 0.882 | 0.063 | 0.708 | 0.432 | 0.986 | 0.075 |
| `tfidf_word_cased` | 0.990 [0.986, 0.994] | 0.488 | 0.502 | 0.611 | 0.419 | 0.998 | 0.036 |
| `regex_caps` | 0.899 [0.885, 0.912] | 0.471 | 0.427 | 0.616 | 0.476 | 0.691 | 0.039 |
| `majority` | 0.098 [0.092, 0.105] | 0.098 | 0.000 | 0.303 | 0.188 | 0.109 | 0.891 |
