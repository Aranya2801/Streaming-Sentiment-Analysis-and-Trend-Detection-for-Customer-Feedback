# Streaming sentiment analysis and trend detection for customer feedback

[![tests](https://github.com/Aranya2801/Streaming-Sentiment-Analysis-and-Trend-Detection-for-Customer-Feedback/actions/workflows/tests.yml/badge.svg)](https://github.com/Aranya2801/Streaming-Sentiment-Analysis-and-Trend-Detection-for-Customer-Feedback/actions/workflows/tests.yml)

When complaints start piling up about a product, an airline or an app, someone
usually notices late, by scrolling a dashboard and thinking "that looks worse than
yesterday". This project is about catching that moment automatically and saying
what the complaints are about, using a stream of short, noisy customer messages.

It has three parts, and each one is tested on real data:

1. a sentiment model that lives inside the stream and learns from whatever labels
   trickle in (`sentstream/models.py`, `sentstream/prequential.py`)
2. change detectors that watch the share of negative feedback and raise an alarm
   when it rises (`sentstream/detectors.py`)
3. per-issue detectors ("cancelled flights are up") plus a short list of words that
   explain each alarm (`sentstream/issues.py`, `sentstream/bursts.py`)

`sentstream/monitor.py` puts the three together, and `app/` is a small FastAPI
service with a live page that you can replay the dataset into.

The finding I didn't expect, and the one I think matters most: once false-alarm
rates are matched, how quickly an imperfect sentiment model catches a change
depends almost only on its Youden's J (TPR − FPR) for the negative class, not on
its accuracy or F1. Delay curves for four very different models collapse onto the
gold-label curve when plotted against J·δ (figure below). So a model picked for
monitoring should be tuned for J. Moving the decision threshold of the same SGD
model from argmax to the J-optimal point cut detection delay by about 21% without
retraining anything.

![delay vs effective shift](results/figures/label_noise_collapse.png)

## Data

[Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)
(Crowdflower, Feb 17 to 24 2015): 14,640 tweets to six US airlines, each labelled
negative / neutral / positive, and negative ones also tagged with a reason
("Late Flight", "Cancelled Flight", "Lost Luggage", ...). I chose it because it has
real timestamps, real customer complaints and issue labels, which is rare. After
dropping 213 exact duplicates, 14,427 tweets are left, 63% of them negative.

Two quirks are worth knowing before reading any of the results:

- American Airlines tweets only start on Feb 22. Before that there are four of
  them. Any volume chart shows a giant "American spike" that is really just the
  collection starting.
- 2,207 of the 2,211 tweets labelled `Delta` are actually addressed to `@JetBlue`
  (the "our fleet's on fleek" tweet is in there). I kept the label as it is, but read
  "Delta" as "JetBlue" below.

The CSV isn't in the repo (it's CC BY-NC-SA 4.0). `python scripts/get_data.py`
downloads it and checks the sha256.

## Setup

Python 3.10+. Works the same on Windows (PowerShell) and Linux/macOS.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/get_data.py
python -m pytest
```

Reproduce everything (about 25 minutes on a 2-core laptop, most of it experiment 2):

```
python experiments/01_prequential.py
python experiments/02_change_detection.py
python experiments/03_issue_detection.py
python experiments/04_case_study.py
```

Each script writes CSVs to `results/tables/`, a JSON summary to `results/` and
figures to `results/figures/`. The committed results are from exactly these runs.

Live demo:

```
python scripts/train_models.py               # trains on Feb 17-18 only
uvicorn app.server:app --port 8000
python scripts/replay.py --rate 100          # in a second terminal
```

Then open http://localhost:8000. The replay sends Feb 19 onwards in time order,
with a human label attached to a random 10% of tweets.

## RQ1: a sentiment model inside the stream

Evaluation is prequential (test-then-train): tweets arrive in time order in batches
of 50, each batch is scored first and only then are its labels revealed. Nothing is
ever scored after being trained on, and the model has to cope with the topic mix
shifting over the week. Hyperparameters were chosen on the first 4,000 tweets only.

| model | macro-F1 | accuracy | notes |
|---|---|---|---|
| online SGD (logistic, hashed word 1-2 grams + char 2-4 grams) | **0.685** | **0.767** | 0.6 ms per tweet, predict + learn |
| online passive-aggressive | 0.685 | 0.762 | |
| batch retrain (TF-IDF + LR, refit every 1,000 labels) | 0.666 | 0.760 | the usual "nightly retrain" |
| online multinomial NB | 0.644 | 0.720 | |
| VADER lexicon | 0.512 | 0.549 | needs no labels |
| frozen after the first 1,000 tweets | 0.615 | 0.724 | online SGD gets 0.692 on the same tweets |

![rolling F1](results/figures/prequential_rolling_f1.png)

Every model dips around tweet 8,500 to 9,500. That's Feb 22, when American's
tweets start arriving and the weekend storm cancellations peak, so the stream
really does drift. The frozen model doesn't recover from it.

Labels are the expensive part, so I also ran it with only a fraction of tweets ever
getting a label (3 seeds each):

| labelled | online SGD | batch retrain |
|---|---|---|
| 100% | 0.685 | 0.666 |
| 20% | 0.612 ± 0.006 | 0.592 ± 0.006 |
| 5% | 0.528 ± 0.011 | 0.468 ± 0.017 |
| 1% | 0.436 ± 0.014 | 0.333 ± 0.024 |

Below roughly 5% labels VADER (0.512, zero labels) is as good as anything trained.
Late labels hurt too: with all labels arriving 1,000 tweets late, online SGD drops
from 0.685 to 0.654, and with 3,000 late, to 0.599.

## RQ2: which change detector, and how much does model error cost?

Here I wanted a fair comparison, which most blog-post comparisons of drift
detectors are not, because each detector is run with its default threshold and a
detector that fires constantly looks fast.

Setup (`experiments/02_change_detection.py`):

- Streams are built from real tweets in the later half of the timeline. At each step
  the stream draws "negative" with probability p_t and then a random real tweet of
  that class. p_t is 0.40, then rises by δ at the change point, either at once
  ("abrupt") or linearly over 1,000 tweets ("gradual").
- The detector sees either the gold label or a model's prediction on that tweet, so
  classifier errors are real errors on real text, not simulated noise.
- Every detector's threshold is calibrated on 300 null streams so that the average
  run length to a false alarm (ARL0) is 5,000 tweets. Every detector gets the same
  1,500-tweet warm-up. The same random draws are used for every detector.
- 300 streams per setting. Delay is counted in tweets after the change; a miss
  counts as 3,000.

Detectors: Bernoulli CUSUM, EWMA chart, Page-Hinkley, a rolling two-window z-test
(what a dashboard does), an ADWIN-style window scan, and Bayesian online
change-point detection (BOCPD, Beta-Bernoulli). Each got a small settings sweep on a
single synthetic δ = 0.08 setting before the real runs.

Median delay with gold labels, abrupt change:

| δ | CUSUM | EWMA | Page-Hinkley | rolling z | window scan | BOCPD |
|---|---|---|---|---|---|---|
| 0.02 | 1158 | 1339 | **1121** | 2972 | 2679 | miss |
| 0.04 | **546** | 678 | 622 | 1052 | 899 | miss |
| 0.06 | **290** | 330 | 337 | 346 | 404 | miss |
| 0.08 | **183** | 208 | 259 | 217 | 279 | 1147 |
| 0.10 | **152** | 158 | 226 | 173 | 189 | 198 |
| 0.20 | 56 | **52** | 96 | 94 | 59 | 58 |

![detector delay](results/figures/detector_delay.png)

- CUSUM is the fastest, or within a few percent of the fastest, at every δ and for
  both change shapes, which is what theory says for a known p0. EWMA is close
  behind.
- The rolling-window z-test needs about twice as many tweets as CUSUM to see a
  2-4 point rise, and misses half of the 2-point rises entirely.
- BOCPD was the disappointment. It is two-sided and spreads its belief over every
  possible run length, so a small one-directional drift never concentrates enough
  posterior mass to beat the calibrated threshold. It works fine for big jumps.
- Page-Hinkley's raw delays look fine, but its false alarms come early (14-18% of
  streams alarm before the change, against 7-12% for the rest at the same ARL0),
  because its running mean starts at zero.

### Classifier quality

Running CUSUM on predicted labels instead of gold ones:

| label source | TPR | FPR | J | median delay at δ = 0.08 |
|---|---|---|---|---|
| gold | 1.00 | 0.00 | 1.00 | 183 |
| online SGD, J-optimal threshold | 0.77 | 0.19 | **0.58** | **395** |
| online NB | 0.81 | 0.29 | 0.52 | 595 |
| online SGD, argmax | 0.94 | 0.46 | 0.48 | 556 |
| VADER | 0.52 | 0.11 | 0.41 | 604 |

Why J: if the model flags a negative tweet with probability TPR and a non-negative
one with probability FPR, the rate the detector sees is p·TPR + (1−p)·FPR, so a rise
of δ in true negativity shows up as a rise of J·δ. CUSUM delay scales roughly as
p(1−p)/(J·δ)², so the curves should line up on a J·δ axis, and they do (top figure).
SGD with argmax has the best F1 of the four models but the worst J apart from
VADER, because it calls almost half of the non-negative tweets negative. Choosing the
threshold that maximises J (0.85 on P(negative), picked on a split inside the
training half) cuts delay by 21% on average across δ.

## RQ3: what went wrong, not just that something did

Same idea, on the stream of negative tweets. Before the change the issue mix is the
natural one; after it, one issue's share is multiplied by 1.5, 2 or 3. There is one
CUSUM per issue (designed for a doubling), each calibrated so the bank of nine gives
about one false alarm per 5,000 complaints. Issue labels come from the annotators,
a classifier (SGD with sqrt-inverse-frequency class weights, macro-F1 0.41) or
keyword rules I wrote after reading about 200 tweets from the first half only
(macro-F1 0.45).

| source | share ×1.5: detected | ×2: detected | ×2: median delay | ×2: wrong issue alarms first |
|---|---|---|---|---|
| gold | 89% | 99% | 250 | 4% |
| classifier | 39% | 69% | 1105 | 13% |
| keywords | 37% | 69% | 1078 | 17% |
| hybrid (source picked per issue by J) | 41% | 69% | 1088 | 13% |

![issue delay](results/figures/issue_delay.png)

With perfect labels the method works well even for small issues. With real labels
it's only reliable for the four big, lexically obvious issues (customer service,
late, cancelled, lost luggage). Rare ones like "longlines" and "Damaged Luggage" are
missed by both sources. The classifier and the rules tie on average but win on
different issues, and per-issue J again predicts which one is faster: the rules win
on Lost Luggage (J 0.66 vs 0.39), the classifier on Customer Service (0.48 vs 0.28).

So I tried the obvious next step. The "hybrid" source picks, for each issue, whichever
of the two had the higher J on a split inside the training half, and runs that
issue's CUSUM on it. On the four big issues it gets the best of both: average median
delay 255 complaints, against 308 for the classifier alone and 513 for the rules.
Over all nine issues the gain is small (1088 vs 1105 and 1078), because for the
mid-sized issues the training split is too small to choose reliably. For example, it
picked the classifier for "Bad Flight", where the rules turned out faster on the
evaluation half.

## Case study: the real week

`experiments/04_case_study.py` replays Feb 19 to 24 through the monitor, one
tweet at a time, grouped by airline. The models are trained on Feb 17-18 only, then
keep learning from a random 10% of labels. There is no ground truth for "real
incidents", so this is only a sanity check. Predicted and true 3-hour negative share
correlate at 0.84.

It raised 10 alerts. Some of them:

| time | airline | alert | words attached |
|---|---|---|---|
| Feb 21 07:18 | Southwest | negative share 0.52 → 0.57 | hold, cancelled, flightled, swa |
| Feb 21 07:51 | Southwest | Cancelled Flight 4% → 11% | hold, cancelled, flightled, atl |
| Feb 21 20:21 | US Airways | negative share 0.77 → 0.78 | philly, philadelphia, hold, dobetter |
| Feb 22 06:42 | US Airways | Cancelled Flight 3% → 7% | hold, hours, reschedule, tuesday |
| Feb 22 08:34 | Delta (JetBlue) | negative share 0.60 → 0.68 | jfk, boston, sxm, closed |

The Southwest one lines up with the cancellations in the data (57 "Cancelled
Flight" tweets on Feb 21, against 2 to 38 on the other days), and "Cancelled
Flightled" is the phrase people actually used that week. The full list is in
`results/tables/case_study_alerts.csv`. Not all alerts are good: one Southwest alert
is labelled "Lost Luggage" while its words are about cancellations (an issue
classifier error), and United's cancellation alert is explained by a burst of
retweets of one news link.

![case study](results/figures/case_study_timeline.png)

American gets no alerts at all, even though its tweets are mostly about
cancellations. Its baseline is learned from its first 300 tweets, which were already
in the middle of the disruption, so the bad state became "normal". A detector with a
learned baseline can't flag something that was already happening when it started
watching. Either give it history, or compare groups against each other.

## How the monitor works

For each message: predict sentiment; update a CUSUM on "is negative" for its group;
if negative, predict the issue and update that group's nine issue CUSUMs; on an
alarm, rank the words in the group's last 150 complaints against everything before
them using weighted log-odds with an informative Dirichlet prior (Monroe et al.
2008), which keeps "flight" and "help" off the list.

Each detector first spends `baseline_n` messages learning its normal rate, then
gets a threshold by simulation for that rate and the requested ARL0
(`calibrate_long`, which keeps only the running-maximum records so long ARL0s don't
need gigabytes). The baseline is the upper one-standard-error bound, not the point
estimate. In early replays, most false alarms came from baselines that happened to
come out a couple of points low. After an alarm the detector re-learns its
baseline.

## Repository layout

```
sentstream/      library: text cleanup, models, prequential eval, detectors,
                 issue rules, burst terms, monitor
experiments/     01-04, one script per research question
results/         tables (csv), summaries (json), figures (png) from the runs above
app/             FastAPI service and a one-file live page
scripts/         get_data, train_models, replay
tests/           pytest, ~15 s
```

## Limitations

- One dataset, one week, one domain. The streams in RQ2 and RQ3 are semi-synthetic:
  the text is real but the change points are injected, and items are drawn
  independently. Real complaints come in correlated bursts (retweets, one angry
  customer tweeting ten times), which will make every detector look worse than here.
- No transformer models. I wanted everything to run in a stream on a laptop CPU.
  A fine-tuned RoBERTa would very likely raise F1, and based on RQ2 the number to
  check is its J, not its F1.
- Only rises in negativity are detected. Sudden improvements are ignored on
  purpose.
- The keyword rules are mine and the case-study reading is mine, so both carry my
  biases.

## Next

- Choose the per-issue source with more data behind the choice (cross-validated J
  instead of one split), or combine the two sources' votes instead of picking one.
- Detect relative to other groups (airline vs all airlines), which would have caught
  American.
- Handle correlated bursts: dedupe near-duplicates and down-weight repeat authors
  before the detector.
- Active learning: send the tweets the model is least sure about to the labelling
  budget instead of a random 10%.

## References

- E. S. Page (1954). Continuous inspection schemes. Biometrika 41.
- S. W. Roberts (1959). Control chart tests based on geometric moving averages. Technometrics 1.
- R. P. Adams, D. J. C. MacKay (2007). Bayesian online changepoint detection. arXiv:0710.3742.
- A. Bifet, R. Gavaldà (2007). Learning from time-changing data with adaptive windowing. SDM.
- J. Gama, R. Sebastião, P. P. Rodrigues (2013). On evaluating stream learning algorithms. Machine Learning 90.
- B. L. Monroe, M. P. Colaresi, K. M. Quinn (2008). Fightin' words. Political Analysis 16(4).
- C. J. Hutto, E. Gilbert (2014). VADER. ICWSM.

## License

MIT for the code. The dataset keeps its own CC BY-NC-SA 4.0 license.
