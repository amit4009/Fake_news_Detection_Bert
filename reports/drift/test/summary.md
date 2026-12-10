# Drift report: test

Verdict: no drift.

Reference window: 1000 predictions. Current window: 1000 predictions.

| Check | Value | Threshold | Drifted | Detail |
|---|---|---|---|---|
| psi_n_chars | 0.013 | 0.200 | no | median 71 -> 72 |
| psi_n_words | 0.016 | 0.200 | no | median 12 -> 12 |
| psi_upper_share | 0.013 | 0.200 | no | median 0.114 -> 0.125 |
| psi_p_fake | 0.017 | 0.200 | no | median 0.0167 -> 0.0206 |
| fake_share_delta | 0.012 | 0.150 | no | 45.3% -> 46.5% |
| oov_rate_delta | -0.005 | 0.100 | no | 27.7% held-out reference -> 27.3% current |
| domain_auc | 0.510 | 0.750 | no | 0.5 = indistinguishable |

Accuracy on predictions with feedback labels (not thresholded):

| Window | Labelled | Accuracy | Macro F1 |
|---|---|---|---|
| reference | 178 | 1.000 | 1.000 |
| current | 178 | 1.000 | 1.000 |
