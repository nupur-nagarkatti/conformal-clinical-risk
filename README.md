# Knowing when the model doesn't know: conformal prediction for breast cancer diagnosis

A classifier that is 97% accurate still gets about 1 in 30 tumours wrong, and it gives no sign of which ones. In medicine, a confident wrong answer is the dangerous kind.

This project wraps a standard classifier in **conformal prediction**. Instead of one label, the model returns a *set* of possible diagnoses with a mathematical guarantee: **the true diagnosis is in the set at least 98% of the time.** When the set contains both labels, the model is saying "I'm not sure", and the case is sent to a clinician.

![Prediction sets](figures/prediction_sets.png)

## Results

Wisconsin Diagnostic Breast Cancer dataset (569 tumours, 30 features from digitized biopsy images). Logistic regression, averaged over 200 random train / calibration / test splits.

| | Plain classifier | Class-conditional conformal (target 98%) |
|---|---|---|
| Accuracy | 97.2% | n/a, outputs sets |
| Malignant tumours misclassified per test split | 3.5, with no warning | n/a |
| Malignant tumours whose true diagnosis is in the set | n/a | **98.1%** |
| Cases deferred to a clinician | 0% | 14.3% |

**The key finding:** standard conformal prediction guarantees coverage *on average across all patients*, and that hides a problem. With a 90% target, it covers benign tumours well but only **85.5% of malignant ones**, the cases that matter most. **Class-conditional (Mondrian) conformal** calibrates each class separately and restores coverage on malignant tumours to **93.1%**, above the target.

![Coverage vs target](figures/coverage_vs_target.png)

The right-hand plot shows the trade-off a hospital would actually choose: a stronger guarantee means more cases go to a human.

Full output: [`results.txt`](results.txt).

## The math

Let $\hat p_y(x)$ be the model's predicted probability for class $y$. Define a **nonconformity score**, how "surprising" the true label is:

$$s(x, y) = 1 - \hat p_y(x)$$

On a held-out calibration set of $n$ cases, compute scores $s_1, \dots, s_n$ and take

$$\hat q = \text{the } \tfrac{\lceil (n+1)(1-\alpha) \rceil}{n} \text{ empirical quantile of } \{s_i\}$$

For a new patient, the prediction set is every label that is not too surprising:

$$C(x) = \{\, y : s(x, y) \le \hat q \,\}$$

**Guarantee.** If calibration and test patients are exchangeable (for example, drawn i.i.d. from the same population), then

$$\mathbb{P}\big(Y_{\text{new}} \in C(X_{\text{new}})\big) \ge 1 - \alpha$$

for **any** model and **any** data distribution, in finite samples.

*Why:* by exchangeability, the new patient's score is equally likely to fall at any rank among the $n+1$ scores. So the probability it lands in the top $\alpha$ fraction is at most $\alpha$. The $(n+1)$ correction in the quantile is what makes this exact, not just approximately true in large samples.

**Class-conditional version.** Run the same procedure separately on calibration cases of each true class, giving one threshold $\hat q_k$ per class. The same argument then gives $\mathbb{P}(Y \in C(X) \mid Y = k) \ge 1-\alpha$ for every class $k$, so the guarantee holds for malignant tumours specifically.

## Why it matters clinically

- **Safe deferral.** Clinicians don't need a model that is always right. They need one that knows when to ask for help.
- **Model-agnostic.** The guarantee holds whether the model is logistic regression, gradient boosting or a deep network.
- **Honest limits.** The guarantee assumes new patients resemble the calibration population. Under distribution shift (a new hospital, a new scanner), it must be recalibrated.

## Run it

```bash
pip install -r requirements.txt
python src/conformal.py
```

Runs in under a minute on a laptop. The dataset ships with scikit-learn, so no download is needed.

## References

- Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World* (2005)
- Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* (2021)
- Street, Wolberg & Mangasarian, *Nuclear feature extraction for breast tumor diagnosis* (1993), source of the dataset
