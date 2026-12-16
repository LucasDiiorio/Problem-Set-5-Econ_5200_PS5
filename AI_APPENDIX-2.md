*Model and date:*

Claude Opus 5.5 · December 15, 2026 (date of the Colab screenshots)

*Version 1 prompt:*

```text
[Prep] Act as a data scientist who has deployed uplift models for
retention targeting and has seen them fail.

[Request] I have a churn model and simulated data where the true
response to a discount is heterogeneous and uncorrelated with churn
risk, and the discount was given at random to half the customers.
Implement a two-model uplift estimator (a T-learner) -- separate
models for treated and control, differenced -- and a single-model
S-learner alternative -- one model with the discount as a feature,
scored with it switched on and off -- then produce a Qini curve
comparing both against targeting by predicted churn risk.

[Iterate] scikit-learn and numpy. Reuse my feature matrix and my
recorded true uplift so I can score the estimators against truth.

[Mechanism Check] Explain what data an uplift model REQUIRES that a
churn model does not, and why fitting one on purely observational
data does not solve the identification problem I described.

[Evaluate] On my data, how much better is uplift targeting than risk
targeting, and do the two estimators recover the true
heterogeneity or just noise?
```

*Reply:*

I'll rebuild your data exactly as your notebook generates it, fit both uplift learners on your training split, and score them against the recorded effect column on your test split.

I wrote both learners and ran them on your data. I rebuilt the data from your notebook's code and seed, and it matches: the risk-ranking row (−1,380.28 / −2,224.74 / −1,196.44 / 1,553.35) is identical to your Step 2.2 table. task_4_1_uplift.py is ready to paste into the empty Task 4.1 cell. It uses your make_churn_pipe, feature lists, train/test split, risk_test, effect_test and DISCOUNT_COST. I tried each learner with two base models: your Phase 1 logistic (C=1) and a shallow gradient-boosted tree model.

**Mechanism check: what an uplift model needs that a churn model doesn't**

A churn model needs features and one outcome per customer. An uplift model needs three more things:

- A treatment flag for every customer.
- Customers who got the discount and customers who didn't, at every feature value you want to score. Without both groups at a given profile, there is no contrast to learn from.
- Treatment that is unconfounded given the features. Who got the discount must be as good as random once you account for the features in the model.

Each customer only ever shows one of y0 or y1, so uplift can't be learned row by row. It comes entirely from comparing treated and control customers who look alike. Your data has all three because the discount was a coin flip.

**Why observational data doesn't fix the identification problem**

Suppose the history came from the growth team's own rule, "discount the high-risk customers." Then the treated customers differ from the control customers in ways that also drive churn. Both learners would credit the discount with that difference. Logged history also contains almost no low-risk customers who got the discount, so there's nothing to compare them against. A T-learner or S-learner is just a regression of outcomes on treatment and features. Neither adds an identifying assumption. If the data isn't randomized (or treatment isn't unconfounded given the features), they confidently estimate the wrong thing. This is exactly why your Step 2.2 trial design matters.

**Uplift targeting vs. risk targeting (true net value on the test set: fee × true effect − &#36;5 per customer targeted)**

| Ranking | 10% | 20% | 30% | 50% | Qini vs truth |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Churn risk (Phase 1) | −&#36;1,380 | −&#36;2,225 | −&#36;1,196 | &#36;1,553 | 0.15 |
| T-learner (logit) | &#36;4,602 | &#36;6,856 | &#36;7,496 | &#36;4,984 | 1.00 |
| S-learner (gbm) | &#36;4,529 | &#36;6,667 | &#36;7,373 | &#36;4,964 | 0.99 |
| T-learner (gbm) | &#36;3,408 | &#36;4,931 | &#36;5,452 | &#36;4,501 | 0.85 |
| S-learner (logit) | −&#36;641 | −&#36;655 | &#36;140 | &#36;1,670 | 0.23 |
| Oracle (true effect) | &#36;4,701 | &#36;6,924 | &#36;7,497 | &#36;4,984 | 1.00 |

At your 30% depth, the best uplift ranking earns about &#36;7,500, against a &#36;1,196 loss from ranking by risk. That's a swing of roughly &#36;8,700 on 3,000 customers, and it captures 99.98% of what targeting by the true effect would earn.

**Did the estimators find real heterogeneity or noise? It depends on the learner and base model:**

- T-learner with logistic recovered the truth almost exactly. Its correlation with the true effect is 0.991, and its segment averages are 0.180 vs the true 0.181 for Price-sensitive, 0.016 vs 0 for Disengaged and 0.008 vs 0 for Loyal. This is partly luck of design: your simulation is logistic in each arm, so each of the two models is correctly specified.
- S-learner with logistic mostly reflects the model's shape, not the data. A single discount coefficient shifts everyone's churn odds by the same amount. That shift moves probabilities most for customers near 50% risk, so the model gives Disengaged customers the largest uplift (0.110, true value 0). Its correlation with truth is 0.175. Your growth team would hit the same failure with any additive model.
- S-learner with trees works (correlation 0.966) because the trees can split on discount × segment. It shrinks the Price-sensitive effect a little, to 0.147.
- T-learner with trees is partly noise. When I shuffled the discount labels in training, its uplift scores still had an SD of 0.088, against 0.123 on the real labels. So most of its spread is overfitting from two separate flexible models. The other three learners' spread drops to a quarter of its real size or less under the same shuffle. Its correlation of 0.735 is real signal, but diluted.

The Qini curve built only from observed outcomes is noisy. The right panel of qini_curves.png uses only the test set's randomized outcomes, which is all you'd have without the planted truth. The good learners still clearly beat risk ranking there. But on that measure the T-logit (0.52) scores above the oracle (0.46), which is impossible on true value. On 3,000 customers, gaps of that size are sampling noise, so the observed Qini can tell good rankings from bad ones but can't separate good from best. For your memo, rank the estimators on the truth-based panel and treat the observed panel as what production data would let you check.

For your truth cell: every number above is printed by the Task 4.1 cell's tables (recovery, placebo, uplift_value).

**task_4_1_uplift.py**

```python
# ---- Task 4.1: Uplift, properly --------------------------------------------
# Paste into the empty code cell under "Task 4.1". Uses objects built earlier:
# train, test, numeric, categorical, make_churn_pipe, risk_test, order,
# effect_test, DISCOUNT_COST, DEPTHS. Uplift here = reduction in churn
# probability from the discount, the same sign as the recorded `effect`.
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier

X_tr, X_te = train[numeric + categorical], test[numeric + categorical]
t_tr, y_tr = train['discount'].to_numpy(), train['churn'].to_numpy()
t_te = test['discount'].to_numpy()

def s_prep():
    # Same preprocessing as the churn pipeline, plus the discount flag as a feature
    return ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numeric),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical),
        ('treat', 'passthrough', ['discount'])
    ])

def t_learner(base, X_fit, t_fit, y_fit, X_score):
    """Two models: control and treated, fit separately, then differenced."""
    m0 = make_churn_pipe(clone(base)).fit(X_fit[t_fit == 0], y_fit[t_fit == 0])
    m1 = make_churn_pipe(clone(base)).fit(X_fit[t_fit == 1], y_fit[t_fit == 1])
    return m0.predict_proba(X_score)[:, 1] - m1.predict_proba(X_score)[:, 1]

def s_learner(base, X_fit, t_fit, y_fit, X_score):
    """One model with discount as a feature, scored with it switched off and on."""
    m = Pipeline([('prep', s_prep()), ('model', clone(base))])
    m.fit(X_fit.assign(discount=t_fit), y_fit)
    p_off = m.predict_proba(X_score.assign(discount=0))[:, 1]
    p_on = m.predict_proba(X_score.assign(discount=1))[:, 1]
    return p_off - p_on

bases = {
    'logit': LogisticRegression(C=1.0, max_iter=1000),            # the Phase 1 winner
    'gbm': HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                          max_iter=200, random_state=42),
}

uplift = {}
for bname, base in bases.items():
    uplift[f'T-learner ({bname})'] = t_learner(base, X_tr, t_tr, y_tr, X_te)
    uplift[f'S-learner ({bname})'] = s_learner(base, X_tr, t_tr, y_tr, X_te)

# ---- 1. Recovery against the recorded truth ----------------------------------
def top_share_ps(score, depth=0.30):
    k = round(depth * len(score))
    top = np.argsort(-score, kind='stable')[:k]
    return (test['segment'].to_numpy()[top] == 'Price-sensitive').mean()

recovery = pd.DataFrame({
    name: {
        'Corr with true effect': np.corrcoef(tau, effect_test)[0, 1],
        'RMSE vs true effect': np.sqrt(np.mean((tau - effect_test) ** 2)),
        'Price-sensitive share of top 30%': top_share_ps(tau),
    } for name, tau in {**uplift, 'Churn risk (Phase 1)': risk_test}.items()
}).T
display(recovery.round(3))

seg_means = pd.DataFrame({'True effect': effect_test, **uplift}, index=test.index)
seg_means['segment'] = test['segment']
display(seg_means.groupby('segment').mean().round(3))

# ---- 2. Placebo: shuffle the discount in training. Any spread left is noise --
placebo_t = np.random.default_rng(7).permutation(t_tr)
placebo = pd.DataFrame({
    name: {
        'Real SD of uplift': uplift[name].std(),
        'Placebo SD of uplift': fn(base, X_tr, placebo_t, y_tr, X_te).std(),
        'Placebo corr with truth': np.corrcoef(fn(base, X_tr, placebo_t, y_tr, X_te),
                                               effect_test)[0, 1],
    }
    for bname, base in bases.items()
    for name, fn in [(f'T-learner ({bname})', t_learner), (f'S-learner ({bname})', s_learner)]
}).T
display(placebo.round(3))

# ---- 3. Qini curves -----------------------------------------------------------
rankings = {'Churn risk (Phase 1)': risk_test, **uplift,
            'Oracle (true effect)': effect_test,
            'Random': np.random.default_rng(42).random(len(test))}

def true_qini(score):
    """Churners prevented if the top-k get the discount, from the recorded truth."""
    idx = np.argsort(-score, kind='stable')
    return np.concatenate([[0], np.cumsum(effect_test[idx])])

def observed_qini(score):
    """Qini from the randomised test outcomes alone (what you'd have in production):
    control churners rescaled to treated count, minus treated churners, among the top k."""
    idx = np.argsort(-score, kind='stable')
    t, y = t_te[idx], y_test[idx]
    n_t, n_c = np.cumsum(t), np.cumsum(1 - t)
    c_t, c_c = np.cumsum(y * t), np.cumsum(y * (1 - t))
    q = c_c * np.divide(n_t, n_c, out=np.zeros(len(t)), where=n_c > 0) - c_t
    return np.concatenate([[0], q])

trapz = getattr(np, 'trapezoid', None) or np.trapz   # works on numpy 1.x and 2.x

def qini_coef(curve):
    # Area between the curve and the straight random line, as a share of the oracle's
    x = np.linspace(0, 1, len(curve))
    rand = x * curve[-1]
    oracle = true_qini(effect_test)
    return trapz(curve - rand, x) / trapz(oracle - x * oracle[-1], x)

frac = np.linspace(0, 1, len(test) + 1)
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
styles = {'Churn risk (Phase 1)': dict(color='firebrick', lw=2),
          'Oracle (true effect)': dict(color='black', ls=':', lw=1.5),
          'Random': dict(color='grey', ls='--', lw=1)}
for name, score in rankings.items():
    st = styles.get(name, dict(lw=1.5, ls='-' if 'T-' in name else '-.'))
    axes[0].plot(frac, true_qini(score), label=name, **st)
    if name != 'Oracle (true effect)':
        axes[1].plot(frac, observed_qini(score), label=name, **st)
axes[0].set_title('Qini against recorded truth\n(expected churners prevented)')
axes[1].set_title('Qini from randomised test outcomes\n(what production data would show)')
for ax in axes:
    ax.set_xlabel('Share of test customers targeted, ranked by score')
    ax.axhline(0, color='k', lw=0.5)
axes[0].set_ylabel('Cumulative churners prevented')
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig('qini_curves.png', dpi=120)
plt.show()

# ---- 4. Net value at your targeting depths (true effect x fee - $5 each) ------
gain = test['monthly_fee'].to_numpy() * effect_test
value_rows = []
for name, score in rankings.items():
    idx = np.argsort(-score, kind='stable')
    row = {'Ranking': name, 'Qini coef (truth)': qini_coef(true_qini(score)),
           'Qini coef (observed)': qini_coef(observed_qini(score))}
    for d in DEPTHS:
        k = round(d * len(test))
        row[f'Net ${int(d*100)}%'] = gain[idx[:k]].sum() - DISCOUNT_COST * k
    value_rows.append(row)
uplift_value = pd.DataFrame(value_rows).set_index('Ranking')
display(uplift_value.round(2))
```

*Version 2 prompt:*

```text
[Prep] Act as a data scientist who has deployed uplift models for
retention targeting and has seen them fail.

[Request] Revise your previous implementation of the T-learner and
S-learner while retaining the original estimators and comparisons.

The original logistic S-learner achieved a correlation of 0.175
with the recorded true treatment effect. Investigate whether this
is caused by its restrictive treatment specification. Add a
logistic S-learner with explicit interactions between discount
assignment and customer segment. Compare it against the original
S-learner and T-learner.

[Iterate] Reuse my existing notebook variables, feature matrix,
training and test sets, recorded treatment effects and preprocessing
pipeline. Keep the code compatible with Google Colab. Do not
regenerate the data or change the original train-test split.

Retain the original logistic regression and gradient boosting
estimators, correlation, RMSE, segment-level treatment effects,
Qini curves and net revenue comparisons.

Improve the placebo test by repeating the treatment-label
permutation 100 times using reproducible random seeds. Fit each
estimator only once per permutation. Report the distribution of
placebo correlations and compare it with the actual correlations.

Review the Qini coefficient calculation. Ensure the observed and
truth-based curves are appropriately scaled and clearly explain
how each coefficient is calculated.

[Mechanism Check] Explain why an additive logistic S-learner may
fail to recover heterogeneous treatment effects and how treatment
interactions address this limitation. Explain why randomized
treatment assignment remains necessary for identification unless
credible observational identification assumptions are satisfied.

[Evaluate] Determine whether the revised S-learner improves the
recovery of true treatment heterogeneity using correlation, RMSE
and segment-level treatment effects.

Calculate paired bootstrap 95% confidence intervals using 1,000
resamples for the difference in true net revenue between each
uplift estimator and churn-risk targeting at the 30% targeting
depth. Recalculate the targeting rankings within each resample.

Report whether each estimator recovers genuine treatment
heterogeneity or fits noise. Compare Version 1 and Version 2
using the actual results without assuming that the revised
estimators perform better.
```

*Reply:*

I'll revise the cell, check the two things you flagged (the placebo code and the Qini scaling) against the Version 1 code, and rerun everything on the same rebuilt data.

Version 2 is in task_4_1_uplift_v2.py; it replaces the Version 1 cell. It uses your existing train/test split, make_churn_pipe, risk_test and effect_test, and doesn't rebuild any data. It ran on the same rebuilt data in about a minute, with the 100 placebo permutations taking most of that. Every Version 1 estimator and number is unchanged.

**Two errors I found in Version 1**

- The placebo code fit each estimator twice. It took the spread from one fit and the correlation from another, separately fitted one. Version 2 fits each estimator once per permutation and reuses the scores for both.
- The observed Qini coefficient was at about half scale. The textbook formula I used, control churners × n_treated/n_control − treated churners, counts only the treated half of the customers. So the curve ended near 90 while the truth curve ends near 192, and I then divided it by the truth curve's area. Version 2 uses k × (control churn rate − treated churn rate) within the top k. That estimates the same thing as the truth curve: expected churners prevented if the top k get the discount.

**How each Qini coefficient is now calculated**

- Both curves are in churners prevented. The truth curve adds up the recorded effect over the top k customers. The observed curve uses only the randomized test outcomes.
- For each curve, I take the area between it and a straight "random" line from 0 to that curve's own endpoint.
- I divide that area by the same area for the oracle's truth curve. So 1 means the ranking matches the true effect, 0 means it's no better than random, and an observed value can go above 1 through sampling noise.

**Mechanism check**

Why the additive S-learner fails. It has one discount coefficient, so it gives every customer the same shift in log-odds. In probability terms, that shift does the most for customers near 50% risk. So the model's pattern of uplift is set by baseline risk, not by who actually responds, and it ranks Disengaged customers first (0.110 estimated, 0 true).

The placebo test confirms this. The additive S-learner's 100 placebo correlations sit at exactly −0.177 or +0.177 (see placebo_correlations.png). Its pattern across customers is fixed by the model's form, and the data only choose the sign. Its actual correlation of 0.175 falls right inside that range (p = 0.505).

Why interactions fix it. Adding discount × segment terms gives each segment its own discount coefficient. The fitted shifts are −0.107 for Loyal, −1.42 for Price-sensitive and −0.061 for Disengaged, against the planted 0, −1.5 and 0. The caveat is that this works because I interacted the variable you planted the effect on. Logistic regression with discount × segment terms is exactly your simulation's model. In real data you don't know which interaction matters, so either the T-learner (which interacts every feature with treatment, since each arm gets its own model) or trees (which find interactions themselves) is the safer default.

Why randomization is still needed. Interactions make the model more flexible, but they don't create a valid comparison group. The estimate is only causal if, within each feature profile, customers who got the discount are comparable to those who didn't. Randomization guarantees that. Logged data from a "discount the high-risk customers" policy breaks it, and the bias then shows up in every interaction coefficient too.

You can only skip randomization if you can defend two assumptions:

- No unmeasured confounders: every factor behind who got the discount is in the feature set.
- Overlap: every kind of customer had some chance of both getting and not getting the discount.

There are also designs that recover randomization in limited settings, such as a hard eligibility cutoff, but they only identify the effect near that cutoff.

**Did the revised S-learner improve recovery? Yes, on all three measures:**

|  | Corr | RMSE | Disengaged | Loyal | Price-sens. |
| :--- | ---: | ---: | ---: | ---: | ---: |
| True effect | – | – | 0.000 | 0.000 | 0.181 |
| S-learner logit, additive (V1) | 0.175 | 0.099 | 0.110 | 0.047 | 0.067 |
| S-learner logit, disc × seg (V2) | 0.999 | 0.011 | 0.013 | 0.010 | 0.179 |
| T-learner logit | 0.991 | 0.015 | 0.016 | 0.008 | 0.180 |
| S-learner gbm | 0.966 | 0.035 | 0.025 | 0.018 | 0.147 |
| T-learner gbm | 0.735 | 0.084 | 0.020 | 0.016 | 0.181 |

It edges out the T-learner on correlation and RMSE, and both put 100% of their top 30% in the Price-sensitive segment.

**Paired bootstrap at 30% depth (1,000 resamples, rankings recalculated in each; the models aren't refit, so this covers test-set sampling variation only)**

| Estimator | Net at 30% | Gain over risk targeting | 95% CI |
| :--- | ---: | ---: | ---: |
| S-learner logit, disc × seg | &#36;7,520 | &#36;8,716 | [&#36;8,041, &#36;9,263] |
| T-learner logit | &#36;7,496 | &#36;8,692 | [&#36;8,030, &#36;9,235] |
| S-learner gbm | &#36;7,373 | &#36;8,569 | [&#36;7,871, &#36;9,120] |
| T-learner gbm | &#36;5,452 | &#36;6,649 | [&#36;5,944, &#36;7,207] |
| S-learner logit, additive | &#36;140 | &#36;1,337 | [&#36;1,013, &#36;1,622] |

Every estimator beats risk targeting (net −&#36;1,196) with an interval that excludes zero. The interacted S-learner's &#36;24 lead over the T-learner is tiny next to intervals about &#36;1,200 wide, so I wouldn't call it better. The oracle earns &#36;7,497, so the top two are already at the ceiling.

**Real heterogeneity or noise? I compared each estimator against its 100 placebo fits. Its p-value counts how many placebo correlations matched or beat the real one. With 100 permutations the smallest possible p-value is 1/101 = 0.010, which means none of them did.**

- T-learner (logit): real. p = 0.010, and its spread across customers is 0.094 against a placebo 97.5th percentile of 0.036. Its placebo correlations range widely, up to 0.94. That happens because the true effect is close to a Price-sensitive indicator, so any random difference between the two arms on segment can line up with it. With this truth, the spread of the scores tells real from placebo more reliably than correlation does.
- S-learner (logit, disc × seg): real. p = 0.010, spread 0.091 against a placebo 97.5th percentile of 0.029.
- S-learner (gbm): real. p = 0.010, spread 0.072 against 0.022.
- T-learner (gbm): real signal mixed with a lot of noise. p = 0.010, but its placebo spread (median 0.088) is about 70% of its actual spread (0.123). This matches the single-permutation result from Version 1.
- S-learner (logit, additive): its pattern across customers reflects the model's form, not data. It detects that the discount works on average (spread 0.034 against a placebo 0.009), but it hasn't learned who responds.

**Version 1 vs Version 2, as the results stand**

- Unchanged: every Version 1 correlation, RMSE, segment mean and net-revenue figure, and the truth-based Qini coefficients.
- The interacted S-learner helped a lot over the additive one, but only matched the T-learner. It didn't beat it in any meaningful way.
- The placebo conclusions are more trustworthy but didn't change direction. One correction: the −0.177 placebo correlation Version 1 reported for the additive S-learner was a single draw from the ±0.177 pair.
- Rescaling the observed Qini changed how the numbers read. The good rankings now score 0.80–1.01 and the bad ones 0.38–0.42, with random at −0.12. On the observed curve, the T-learner (1.01) still scores above the oracle (0.88), and churn-risk targeting gets 0.38 against 0.15 on truth. So test-set noise moves this coefficient by roughly ±0.2. It separates good rankings from bad ones but can't rank the good ones against each other.

For your truth cell, every number above comes from the printed tables recovery, seg_means, placebo, uplift_value and boot_table, plus the coefficient lines.

**task_4_1_uplift_v2.py**

```python
# ---- Task 4.1: Uplift, properly (Version 2) ---------------------------------
# Paste into the Task 4.1 code cell, replacing Version 1. It reuses objects built
# earlier in the notebook and does not regenerate data or re-split:
#   train, test, numeric, categorical, make_churn_pipe, risk_test,
#   effect_test, DISCOUNT_COST, DEPTHS
# Uplift = reduction in churn probability caused by the discount, the same
# sign as the recorded `effect` column.
import time
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

trapz = getattr(np, 'trapezoid', None) or np.trapz      # numpy 1.x and 2.x (Colab)

X_tr, X_te = train[numeric + categorical], test[numeric + categorical]
t_tr, y_tr = train['discount'].to_numpy(), train['churn'].to_numpy()
t_te, y_te = test['discount'].to_numpy(), test['churn'].to_numpy()
seg_te = test['segment'].to_numpy()
gain_te = test['monthly_fee'].to_numpy() * effect_test   # true $ value of treating each customer

# Interaction columns: discount x segment, with Loyal as the reference segment,
# so the discount main effect is Loyal's effect and each interaction is a gap.
INTERACT_SEGS = ['Price-sensitive', 'Disengaged']
inter_cols = [f'disc_x_{s}' for s in INTERACT_SEGS]

def with_treatment(X, t, interact=False):
    out = X.assign(discount=t)
    if interact:
        for s, c in zip(INTERACT_SEGS, inter_cols):
            out[c] = t * (X['segment'].to_numpy() == s)
    return out

def s_prep(interact=False):
    # The churn pipeline's preprocessing, plus the treatment columns passed through
    treat_cols = ['discount'] + (inter_cols if interact else [])
    return ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numeric),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical),
        ('treat', 'passthrough', treat_cols)
    ])

def t_learner(base, X_fit, t_fit, y_fit, X_score):
    """Two models, control and treated, fit separately, then differenced."""
    m0 = make_churn_pipe(clone(base)).fit(X_fit[t_fit == 0], y_fit[t_fit == 0])
    m1 = make_churn_pipe(clone(base)).fit(X_fit[t_fit == 1], y_fit[t_fit == 1])
    return m0.predict_proba(X_score)[:, 1] - m1.predict_proba(X_score)[:, 1]

def s_learner(base, X_fit, t_fit, y_fit, X_score, interact=False):
    """One model with the treatment columns as features, scored switched off and on."""
    m = Pipeline([('prep', s_prep(interact)), ('model', clone(base))])
    m.fit(with_treatment(X_fit, t_fit, interact), y_fit)
    p_off = m.predict_proba(with_treatment(X_score, 0, interact))[:, 1]
    p_on = m.predict_proba(with_treatment(X_score, 1, interact))[:, 1]
    return p_off - p_on

logit = LogisticRegression(C=1.0, max_iter=1000)            # the Phase 1 winner
gbm = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                     max_iter=200, random_state=42)

# name -> function(t_fit) returning uplift scores on the test set
estimators = {
    'T-learner (logit)':          lambda t: t_learner(logit, X_tr, t, y_tr, X_te),
    'S-learner (logit, additive)': lambda t: s_learner(logit, X_tr, t, y_tr, X_te),
    'S-learner (logit, disc x seg)': lambda t: s_learner(logit, X_tr, t, y_tr, X_te, interact=True),
    'T-learner (gbm)':            lambda t: t_learner(gbm, X_tr, t, y_tr, X_te),
    'S-learner (gbm)':            lambda t: s_learner(gbm, X_tr, t, y_tr, X_te),
}
uplift = {name: fit(t_tr) for name, fit in estimators.items()}

def safe_corr(a, b):
    # A placebo fit can return a constant score (e.g. trees never split on discount)
    return 0.0 if np.std(a) == 0 else np.corrcoef(a, b)[0, 1]

# ---- 1. Recovery against the recorded truth ----------------------------------
def top_share_ps(score, depth=0.30):
    top = np.argsort(-score, kind='stable')[:round(depth * len(score))]
    return (seg_te[top] == 'Price-sensitive').mean()

scores_all = {**uplift, 'Churn risk (Phase 1)': risk_test}
recovery = pd.DataFrame({
    name: {'Corr with true effect': safe_corr(s, effect_test),
           'RMSE vs true effect': np.sqrt(np.mean((s - effect_test) ** 2)),
           'Price-sensitive share of top 30%': top_share_ps(s)}
    for name, s in scores_all.items()
}).T
print('Recovery of the true effect (test set, n =', len(test), ')')
display(recovery.round(3))

seg_means = pd.DataFrame({'True effect': effect_test, **uplift}, index=test.index)
seg_means['segment'] = seg_te
print('Mean uplift by segment (true vs estimated)')
display(seg_means.groupby('segment').mean().T.round(3))

# Coefficients of the interacted S-learner, on the log-odds scale (negative = discount lowers churn)
s_int = Pipeline([('prep', s_prep(True)), ('model', clone(logit))])
s_int.fit(with_treatment(X_tr, t_tr, True), y_tr)
names = s_int.named_steps['prep'].get_feature_names_out()
coefs = pd.Series(s_int.named_steps['model'].coef_[0], index=names)
treat_coefs = coefs[[f'treat__{c}' for c in ['discount'] + inter_cols]]
print('Interacted S-learner, treatment terms (log-odds):')
print('  Loyal (discount main effect):      ', round(treat_coefs.iloc[0], 3))
for s, v in zip(INTERACT_SEGS, treat_coefs.iloc[1:]):
    print(f'  {s} (main + interaction):'.ljust(38), round(treat_coefs.iloc[0] + v, 3))
print('  Planted shift in Step 1.1: Loyal 0.0, Price-sensitive -1.5, Disengaged 0.0')

# ---- 2. Placebo: 100 reproducible permutations of the training discount -------
# Each permutation keeps the outcomes and features but breaks the link between
# treatment and outcome. Each estimator is fit once per permutation; its scores
# are reused for both the correlation and the spread.
N_PERM = 100
t0 = time.time()
plac_corr = {name: np.empty(N_PERM) for name in estimators}
plac_sd = {name: np.empty(N_PERM) for name in estimators}
for i in range(N_PERM):
    t_perm = np.random.default_rng(1000 + i).permutation(t_tr)   # seeds 1000..1099
    for name, fit in estimators.items():
        s = fit(t_perm)
        plac_corr[name][i] = safe_corr(s, effect_test)
        plac_sd[name][i] = s.std()
print(f'Placebo loop: {N_PERM} permutations in {time.time() - t0:.0f}s')

placebo = pd.DataFrame({
    name: {
        'Actual corr': safe_corr(uplift[name], effect_test),
        'Placebo corr: mean': plac_corr[name].mean(),
        'Placebo corr: 2.5%': np.percentile(plac_corr[name], 2.5),
        'Placebo corr: 97.5%': np.percentile(plac_corr[name], 97.5),
        'Placebo corr: max': plac_corr[name].max(),
        # one-sided permutation p-value, counting the actual fit as one draw
        'Perm. p-value': (1 + np.sum(plac_corr[name] >= safe_corr(uplift[name], effect_test))) / (N_PERM + 1),
        'Actual SD of uplift': uplift[name].std(),
        'Placebo SD: median': np.median(plac_sd[name]),
        'Placebo SD: 97.5%': np.percentile(plac_sd[name], 97.5),
    } for name in estimators
}).T
display(placebo.round(3))

fig, axes = plt.subplots(1, len(estimators), figsize=(3.2 * len(estimators), 3), sharey=True)
for ax, name in zip(axes, estimators):
    ax.hist(plac_corr[name], bins=20, color='lightgrey', edgecolor='grey')
    ax.axvline(safe_corr(uplift[name], effect_test), color='firebrick', lw=2, label='actual')
    ax.set_title(name, fontsize=9)
    ax.set_xlabel('corr with true effect')
axes[0].set_ylabel('placebo fits (of 100)')
axes[0].legend(fontsize=8)
plt.suptitle('Placebo correlations (grey) vs actual (red)', y=1.03)
plt.tight_layout()
plt.savefig('placebo_correlations.png', dpi=120, bbox_inches='tight')
plt.show()

# ---- 3. Qini curves: both in the same units ------------------------------------
# Both curves estimate the same quantity: expected churners prevented if the
# top-k customers by a score are given the discount.
#   Truth:     Q_true(k) = sum of recorded `effect` over the top k.
#   Observed:  Q_obs(k)  = k * (control churn rate - treated churn rate) among the top k,
#              using only the randomised test outcomes (what production data offers).
# Version 1 used the textbook form c_c * n_t/n_c - c_t, which counts only the
# treated half; it ended near 90 rather than ~190 and was then divided by the
# truth oracle's area, so its observed coefficients were about half-scale.
rankings = {**scores_all, 'Oracle (true effect)': effect_test,
            'Random': np.random.default_rng(42).random(len(test))}

def true_qini(score, eff=effect_test):
    idx = np.argsort(-score, kind='stable')
    return np.concatenate([[0], np.cumsum(eff[idx])])

def observed_qini(score):
    idx = np.argsort(-score, kind='stable')
    t, y = t_te[idx], y_te[idx]
    n_t, n_c = np.cumsum(t), np.cumsum(1 - t)
    r_t = np.divide(np.cumsum(y * t), n_t, out=np.zeros(len(t)), where=n_t > 0)
    r_c = np.divide(np.cumsum(y * (1 - t)), n_c, out=np.zeros(len(t)), where=n_c > 0)
    k = np.arange(1, len(t) + 1)
    q = np.where((n_t > 0) & (n_c > 0), k * (r_c - r_t), 0.0)
    return np.concatenate([[0], q])

def area_above_random(curve):
    # Area between the curve and the straight line from 0 to the curve's own endpoint
    x = np.linspace(0, 1, len(curve))
    return trapz(curve - x * curve[-1], x)

ORACLE_AREA = area_above_random(true_qini(effect_test))
def qini_coef(curve):
    # Share of the truth oracle's area above random. 1 = ranks like the truth, 0 = random.
    return area_above_random(curve) / ORACLE_AREA

frac = np.linspace(0, 1, len(test) + 1)
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True)
styles = {'Churn risk (Phase 1)': dict(color='firebrick', lw=2.5),
          'Oracle (true effect)': dict(color='black', ls=':', lw=2),
          'Random': dict(color='grey', ls='--', lw=1),
          'T-learner (logit)': dict(color='tab:blue', lw=1.5),
          'S-learner (logit, additive)': dict(color='tab:orange', ls='-.', lw=1.5),
          'S-learner (logit, disc x seg)': dict(color='tab:purple', lw=1.5),
          'T-learner (gbm)': dict(color='tab:green', lw=1.5),
          'S-learner (gbm)': dict(color='tab:cyan', ls='-.', lw=1.5)}
for name, score in rankings.items():
    axes[0].plot(frac, true_qini(score), label=name, **styles[name])
    axes[1].plot(frac, observed_qini(score), label=name, **styles[name])
axes[0].set_title('Qini against recorded truth')
axes[1].set_title('Qini from randomised test outcomes only')
for ax in axes:
    ax.set_xlabel('Share of test customers targeted, ranked by score')
    ax.axhline(0, color='k', lw=0.5)
axes[0].set_ylabel('Expected churners prevented')
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig('qini_curves_v2.png', dpi=120)
plt.show()

# ---- 4. Net value at each targeting depth (true effect x fee - $5 each) -------
value_rows = []
for name, score in rankings.items():
    idx = np.argsort(-score, kind='stable')
    row = {'Ranking': name, 'Qini coef (truth)': qini_coef(true_qini(score)),
           'Qini coef (observed)': qini_coef(observed_qini(score))}
    for d in DEPTHS:
        k = round(d * len(test))
        row[f'Net ${int(d*100)}%'] = gain_te[idx[:k]].sum() - DISCOUNT_COST * k
    value_rows.append(row)
uplift_value = pd.DataFrame(value_rows).set_index('Ranking')
display(uplift_value.round(2))

# ---- 5. Paired bootstrap: uplift minus churn-risk net value at 30% ------------
# Resample test customers with replacement; in each resample re-rank everyone by
# each score and take the top 30% of the resample. Scores are held fixed (the
# models are not refit), so this captures test-set sampling variation only.
B, DEPTH = 1000, 0.30
boot_gen = np.random.default_rng(42)
n_te = len(test)
k30 = round(DEPTH * n_te)

def net_top(score_b, gain_b):
    top = np.argsort(-score_b, kind='stable')[:k30]
    return gain_b[top].sum() - DISCOUNT_COST * k30

boot_diff = {name: np.empty(B) for name in uplift}
for b in range(B):
    rows = boot_gen.integers(0, n_te, n_te)
    g = gain_te[rows]
    risk_net = net_top(risk_test[rows], g)
    for name, s in uplift.items():
        boot_diff[name][b] = net_top(s[rows], g) - risk_net

risk_30 = uplift_value.loc['Churn risk (Phase 1)', 'Net $30%']
boot_table = pd.DataFrame({
    name: {'Net $30%': uplift_value.loc[name, 'Net $30%'],
           'Diff vs risk': uplift_value.loc[name, 'Net $30%'] - risk_30,
           'Lower 95%': np.percentile(d, 2.5),
           'Upper 95%': np.percentile(d, 97.5)}
    for name, d in boot_diff.items()
}).T
print('Paired bootstrap, 1,000 resamples: uplift minus churn-risk targeting at 30% depth ($)')
display(boot_table.round(2))
```
