# A regex beat my BERT model: what I learned about shortcut learning

*Draft for a blog post. Code, data card and every number:
[github.com/amit4009/fake-news-detection-qlora](https://github.com/amit4009/fake-news-detection-qlora).*

I had a fake-news classifier I was happy with. A BERT model, trained on the ISOT "Fake and Real
News" dataset, classified headlines with 86% accuracy. Then I wrote a one-line baseline: label a
headline fake if it contains a word in ALL CAPS. It scored 88.3%. My model scored 87.3%.

This post is about what that regex was telling me, and how I rebuilt the project so the next
model could not cheat the same way.

## What the regex knew

ISOT's true headlines are all from Reuters. Its fake headlines come from a small set of websites
flagged around the 2016 US election. Those sites have a house style: capital letters ("BREAKING",
"WATCH", "SHOCKING"), "[Video]" tags, curly quotes. Reuters headlines have none of it.

So the label is predictable from typography. A model does not need to understand a claim, or even
read the words, to score well. And the dataset gives away more than style: the `subject` column
never overlaps between the classes, and 99% of true article bodies contain a "(Reuters)" byline.
A model given either would be close to perfect for reasons that have nothing to do with fake news.

There was also a plain leak. About 14% of the headlines were duplicates (6,178 of 44,898 after
normalizing case and punctuation), and a random split put copies of the same headline in both
training and test.

## Measuring the shortcut

You cannot fix what you do not measure, so I added test sets that remove each shortcut:

- **Deduplicate before splitting**, on a normalized key, and assert that no title appears in two
  splits.
- **A style-neutralized test set**: the same test headlines, lowercased, with plain ASCII
  punctuation and the tags removed. The content is unchanged; the style cues are gone.
- **A temporal split**: train on the oldest days, test on the newest. In this dataset that also
  shifts the label balance from 57% fake to 11% fake, which is why I report macro F1 and not
  accuracy (always answering "true" scores 89% accuracy there).
- **Out-of-domain sets**: PolitiFact and GossipCop headlines from FakeNewsNet, never used for
  training or model selection.

The style-neutral set is the one that matters. Here is what it did to the models, in macro F1:

| Model | Raw test | Style-neutral test |
|---|---:|---:|
| Regex: any ALL-CAPS word | 0.872 | 0.350 |
| TF-IDF + logistic regression, case kept | 0.991 | 0.357 |
| TF-IDF + logistic regression, lowercased | 0.953 | 0.938 |
| Qwen2.5-1.5B fine-tuned (QLoRA), no fixes | **0.999** | **0.358** |
| Qwen2.5-1.5B fine-tuned (QLoRA), both fixes below | 0.999 | 0.981 |

The most instructive row is the fourth. A 1.5-billion-parameter language model, fine-tuned with
QLoRA, scored 0.999 on the raw test set and 0.358 on the same headlines in lowercase: no better
than always guessing the majority class. It learned the cheapest signal available, exactly like
the regex, and a raw test score could not tell the difference.

## Two fixes that worked

**Train on the hard version.** Each epoch, half of the training headlines are replaced by their
style-neutralized form. The model can no longer rely on capitals, because half the time they are
gone, so it has to use the words.

**Select on the hard version.** My first pilot chose the best checkpoint on ordinary validation
data. Validation F1 was 1.00 and the style-neutral test score was 0.60: the validation set could
not see the shortcut, so it happily picked a checkpoint that used it. Checkpoint selection is
training too: whatever you select on is what you optimize. With both fixes, the same pilot reached
0.956, and the full run 0.981.

I changed both things at once, so I cannot tell you how much each one contributes on its own.
That ablation is the next experiment I would run.

The lowercased TF-IDF model is the honest baseline: it cannot see case at all and scores 0.938.
The fine-tuned model beats it by 4 points, with confidence intervals that do not overlap.

## What it still cannot do

On PolitiFact and GossipCop the fine-tuned models score 0.59 to 0.61 and about 0.30, below the
TF-IDF baselines and, on GossipCop, below a majority-class guess. When I replayed GossipCop
headlines through the deployed service, it labelled 86% of them fake. 25% are.

The style fix did not change the deeper problem. "Fake" in ISOT means "written by one of these
websites in 2016-17". Remove the typography and the model learns their topics and phrasing
instead. A celebrity gossip headline looks more like those sites than like Reuters, so it gets
called fake.

I did not tune anything on the out-of-domain sets. That would have improved the numbers and made
them meaningless, because they would no longer be test sets. Instead the model card says what the
model is for, and the service watches for this failure: a drift report compares recent headlines
with the training distribution, and in replayed GossipCop traffic a classifier could tell the two
apart with an AUC of 0.98.

## What I would tell my earlier self

1. **Write the dumbest baseline first.** A majority class and a one-line regex took ten minutes and
   told me more about the dataset than the BERT model did.
2. **A high score on a random split is a question, not an answer.** Ask what else predicts the
   label: source, style, date, duplicates, metadata columns.
3. **Build the test set that removes the shortcut**, and make it the number you report.
4. **Model selection is part of training.** If you select on data with the shortcut, you will
   select the shortcut.
5. **Out-of-domain numbers are not for tuning.** Report them, and monitor for them in production.
6. **A bigger model does not fix a dataset problem.** The 1.5B model learned the shortcut as
   eagerly as the regex encoded it.

The project now runs end to end: leak-free data pipeline, MLflow tracking, QLoRA fine-tuning on an
8 GB laptop GPU in about 20 minutes, a calibrated FastAPI service on CPU, an on-demand AWS
deployment, and drift monitoring. But the most useful thing in it is still the regex.
