# Drift report: politifact

Verdict: **DRIFT** in psi_n_chars, psi_n_words, psi_upper_share, psi_p_fake, fake_share_delta, domain_auc.

Reference window: 1000 predictions. Current window: 900 predictions.

| Check | Value | Threshold | Drifted | Detail |
|---|---|---|---|---|
| psi_n_chars | 0.754 | 0.200 | yes | median 71 -> 60 |
| psi_n_words | 0.676 | 0.200 | yes | median 12 -> 10 |
| psi_upper_share | 0.856 | 0.200 | yes | median 0.114 -> 0.167 |
| psi_p_fake | 1.892 | 0.200 | yes | median 0.0167 -> 0.992 |
| fake_share_delta | 0.239 | 0.150 | yes | 45.3% -> 69.2% |
| oov_rate_delta | 0.066 | 0.100 | no | 27.7% held-out reference -> 34.3% current |
| domain_auc | 0.869 | 0.750 | yes | 0.5 = indistinguishable |

Accuracy on predictions with feedback labels (not thresholded):

| Window | Labelled | Accuracy | Macro F1 |
|---|---|---|---|
| reference | 178 | 1.000 | 1.000 |
| current | 162 | 0.636 | 0.633 |
