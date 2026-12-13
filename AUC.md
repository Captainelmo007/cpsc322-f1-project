# AUC (Area Under the ROC Curve)

## One-sentence definition

AUC is the probability that, if you pick one driver who finished on the podium and one who did not, the model gave the podium finisher the **higher score**.

## How to read it

| AUC | Meaning |
|---|---|
| 1.0 | Perfect: every podium finisher is scored above every non-finisher |
| 0.9 | Excellent: right about 90% of the time |
| 0.5 | No better than a coin flip (what you get from random or useless scores) |
| below 0.5 | Worse than guessing (the ranking is backwards) |

Our random forest scores **AUC 0.930** on the 2019-2024 races. A random podium finisher gets a higher score than a random non-finisher about 93% of the time.

## Where the name comes from

Most classifiers output a score (here, the chance of a podium). To turn it into a yes/no prediction you pick a cutoff: "predict podium if score >= cutoff". Sweeping the cutoff from strict to lenient gives different trade-offs, and for each cutoff we measure two rates:

- **True positive rate (recall):** the share of real podium finishers the model catches.
- **False positive rate:** the share of non-finishers the model wrongly flags.

Plotting the true positive rate against the false positive rate across all cutoffs draws the **ROC curve** (Receiver Operating Characteristic). **AUC is the area under that curve.** A model that guesses randomly follows the diagonal (area 0.5). A perfect model hugs the top-left corner (area 1.0).

Here is our random forest's actual ROC curve on the 2019-2024 test races (shaded area = AUC):

![ROC curve of the random forest on 2019-2024 races, AUC 0.930](roc_curve.svg)

Reading the curve: the closer it bows toward the top-left, the better. Each point is one cutoff. Moving up and to the right means a more lenient cutoff, which catches more real podium finishers but also flags more non-finishers. The dashed diagonal is random guessing. (Regenerate with `.venv/bin/python roc_plot.py`.)

## Why we use it for this project

- **It handles the class imbalance.** Only about 15% of rows are podium finishes, so a model that always says "no podium" is 85% accurate but has an AUC of exactly 0.5. Accuracy rewards that useless model. AUC doesn't.
- **It is easy to compare.** A single number between 0.5 and 1.0 lets us ask how much worse the model gets when an attribute is removed.

## How we use it: drop-column importance

1. Train the random forest on 2003-2018 with all 9 attributes and record the test AUC (2019-2024).
2. For each attribute, retrain the forest without it and record the test AUC again.
3. The **change in AUC** is that attribute's importance. A big drop means the forest needed it. No drop means the attribute was unnecessary, or other attributes carry the same information.

Each AUC is averaged over 5 random forest seeds, because forests are random and a single run can wobble by about 0.003.


