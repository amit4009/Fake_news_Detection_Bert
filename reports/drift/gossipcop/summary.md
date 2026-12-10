# Drift report: gossipcop

Verdict: **DRIFT** in psi_upper_share, psi_p_fake, fake_share_delta, oov_rate_delta, domain_auc.

Reference window: 1000 predictions. Current window: 1000 predictions.

| Check | Value | Threshold | Drifted | Detail |
|---|---|---|---|---|
| psi_n_chars | 0.184 | 0.200 | no | median 71 -> 69 |
| psi_n_words | 0.093 | 0.200 | no | median 12 -> 12 |
| psi_upper_share | 1.819 | 0.200 | yes | median 0.114 -> 0.169 |
| psi_p_fake | 3.723 | 0.200 | yes | median 0.0167 -> 1 |
| fake_share_delta | 0.411 | 0.150 | yes | 45.3% -> 86.4% |
| oov_rate_delta | 0.228 | 0.100 | yes | 27.7% held-out reference -> 50.6% current |
| domain_auc | 0.978 | 0.750 | yes | 0.5 = indistinguishable |

Accuracy on predictions with feedback labels (not thresholded):

| Window | Labelled | Accuracy | Macro F1 |
|---|---|---|---|
| reference | 178 | 1.000 | 1.000 |
| current | 178 | 0.287 | 0.285 |
