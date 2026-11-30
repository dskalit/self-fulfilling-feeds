# Self-Fulfilling Feeds Findings

Three experiments on one question: can a recommender that never sees gender still change how men's and women's opinions develop, just because it sees more of one group? This page sets out what each experiment found and what it would mean socially.

**Baseline** (`sfp/config.py`, 25 Nov 2026, still marked provisional):
`N = 1000` · `T = 10` · `K = 1.5` · `α = 3` · `β = 3` · `s = 1` · `Δ = 0.5` · `σ = 0.3` · share women 0.44 · `ρ = 2.4` · `λ = 5`

Opinions sit on an arbitrary scale where men start at +0.25 and women at −0.25. Everything here describes the model, not a real platform.

## Bottom line

| | |
|---|---|
| ✅ **Supported** | A recommender that never sees gender changes how the two groups mix. Perfect personalisation divides them most. A platform can also move one group's opinions by changing only who that group meets. |
| ❌ **Not supported** | The recommender accidentally pulling the quieter group (women) toward the louder group's (men's) views. Wherever estimation error moved anyone, it moved men toward women. Women's opinions stayed where they were. |
| ⚠️ **Not shown yet** | The self-fulfilling signature, where the platform grows more accurate because people moved toward its guesses. All three experiments hint at it, but none has the control run needed to attribute it to the recommender. |

## The model in brief

Each agent has an opinion `x` and an original opinion `θ`. Opinions follow Baumann et al. (2020), with an anchor that pulls each agent back toward where they started:

```
dx_i/dt = −x_i + s·θ_i + K · Σ_j A_ij(t) · tanh(α · x_j)
```

Active agents contact 10 others, preferring people with similar opinions. The platform decides who counts as similar. It only has noisy observations of people when they post, so for quieter users it leans on the platform-wide average:

```
x̂_i = w_i · own_mean_i + (1 − w_i) · pooled_mean,   w_i = n_i / (n_i + λ)
```

Men are 56% of agents and post 2.4 times as often, so the pooled mean is mostly men's, and the platform's guesses about women are the least informed.

---

## Experiment 1: the same population under three platforms

`experiments/exp_baseline.py` · 5 seeds

Does a recommender working from noisy estimates produce different outcomes from random matching or perfect matching? Every platform uses the same seeds, so any difference comes from the platform.

![Experiment 1: mean opinion by platform, and prediction error](../figures/exp_baseline.png)

| Platform | Mean men | Mean women | Gap | Extremity | Share positive |
|---|--:|--:|--:|--:|--:|
| None (random partners) | +0.846 | +0.220 | 0.626 | 0.613 | 0.88 |
| True (perfect matching) | +0.784 | −0.495 | 1.279 | 0.907 | 0.53 |
| **Predictive (our mechanism)** | **+0.558** | **−0.489** | **1.048** | **0.854** | **0.50** |

**Findings**
- With random partners, everyone drifts positive. Women cross zero around t ≈ 2 and end at +0.22.
- Perfect matching splits the population into two camps along gender lines. Men are 56% of agents, and the share with a positive opinion is 53%.
- The predictive platform lands in between. Compared with perfect matching, men end 0.23 lower. Women end 0.006 higher, which is inside the seed spread.
- The platform's error against current opinions peaks near 0.55 at t ≈ 2, then falls to 0.33. Its error against original opinions rises to about 0.53 and levels off.

**Social meaning**
- The most accurate personalisation produced the deepest split. Showing people others who think like them sorts them along whatever line their opinions already follow.
- A rougher recommender mixed the groups more, mainly by making men less extreme.
- With no algorithm at all, the louder group may still set the common view, simply because most of what anyone reads comes from them. This explanation is untested.

**Limits**
The error curves exist only for the predictive platform. People's opinions also move away from where they started with no recommender at all, and any estimator's error against current opinions falls once those opinions settle. So the falling error does not yet show that the recommender caused anything. The explanation of the random-partners result needs a run with `ρ = 1`.

---

## Experiment 2: unintentional bias across activity gap and pooling

`experiments/exp_unintentional_bias.py` · 5 × 5 grid · 3 seeds per cell

How does the predictive recommender's effect depend on how much more men post (`ρ`) and how hard the platform leans on the pooled mean (`λ`)? Each cell compares the predictive platform with perfect matching on the same seeds. A positive "pull" means a group ended closer to the other group than it would under perfect matching.

![Experiment 2: heatmaps of women's pull, men's pull and their difference](../figures/exp_unintentional_bias.png)

Each panel in the figure has its own colour scale. Women's pull peaks at about 0.06, men's at about 0.31, so compare the numbers below rather than the shades.

**Women's pull toward men**

| λ \ ρ | 1.0 | 1.5 | 2.0 | 2.4 | 3.0 |
|--:|--:|--:|--:|--:|--:|
| 20 | +0.026 | −0.012 | −0.002 | +0.005 | +0.061 |
| 10 | +0.003 | −0.024 | +0.010 | +0.006 | +0.040 |
| 5 | −0.021 | −0.035 | −0.008 | +0.007 | +0.018 |
| 2 | −0.007 | −0.039 | −0.017 | −0.004 | +0.035 |
| 0 | −0.008 | +0.009 | +0.006 | +0.011 | +0.024 |

**Men's pull toward women**

| λ \ ρ | 1.0 | 1.5 | 2.0 | 2.4 | 3.0 |
|--:|--:|--:|--:|--:|--:|
| 20 | +0.083 | +0.196 | +0.246 | +0.259 | +0.307 |
| 10 | +0.043 | +0.151 | +0.228 | +0.254 | +0.286 |
| 5 | +0.042 | +0.118 | +0.194 | +0.206 | +0.242 |
| 2 | −0.000 | +0.097 | +0.126 | +0.142 | +0.164 |
| 0 | −0.043 | −0.016 | −0.008 | −0.012 | −0.001 |

**Findings**
- The experiment's prediction failed. We expected women's pull to grow with `ρ`. It stays between −0.04 and +0.06 with no steady trend.
- Men's pull is the real effect. It grows with both `ρ` and `λ`, reaching +0.31 at `ρ = 3`, `λ = 20`.
- With no pooling (`λ = 0`) both pulls are about zero, as they should be.
- Even with equal activity (`ρ = 1`), heavy pooling pulls men by up to +0.08.

**Social meaning**
- The bias works through what the loud group gets shown. A coarsely personalised feed puts heavy posters in front of more people who disagree with them, and they become less extreme.
- Men stay on their side. They end less far out, and they do not take on women's views.
- The quieter group's average opinion does not change. If the project argues harm to the quiet group, the harm has to be worse matching, not shifted opinions.
- None of this makes the coarse recommender fairer. How well quiet users are served was not measured here.

**Limits**
There were 3 seeds per cell. The cell that should read exactly zero (`ρ = 1`, `λ = 0`) reads −0.043 for men, which puts noise near 0.04. That is enough to swamp every value in the women's grid. We have not traced why pooling moves men. The anchor `s = 1` may be what holds women in place, and a weaker anchor has not been tried. "Pull" is measured against perfect matching, not against random partners.

---

## Experiment 3: deliberate steering

`experiments/exp_steering.py` · 3 seeds · target x = +1

The platform now nudges its estimates toward a target on the men's side, for women only (targeted) or for everyone (untargeted): `x̂ ← x̂ + κ·(target − x̂)`. It never edits anyone's opinion directly. Any movement comes from the new contacts.

![Experiment 3: opinions and prediction error under five steering conditions](../figures/exp_steering.png)

The untargeted lines (dashed) sit on top of the no-steering line in every panel.

| Condition | Mean women | Mean men | Error on women vs now | Error on women vs original |
|---|--:|--:|--:|--:|
| No steering | −0.493 | +0.557 | 0.468 | 0.475 |
| **Targeted, κ = 0.25** | **−0.283** | **+0.406** | **0.474** | **0.510** |
| **Targeted, κ = 0.5** | **−0.099** | **+0.421** | **0.356** | **0.483** |
| Untargeted, κ = 0.25 | −0.493 | +0.557 | 0.468 | 0.475 |
| Untargeted, κ = 0.5 | −0.491 | +0.557 | 0.468 | 0.482 |

**Findings**
- Targeting women moves their mean by +0.21 at `κ = 0.25` and +0.39 at `κ = 0.5`. At `κ = 0.5` they end near zero instead of at −0.49.
- Untargeted steering changes nothing. This follows from the model: moving everyone's estimate by the same fraction leaves who is closest to whom unchanged.
- Men fall by about 0.15 under targeted steering, though nobody targeted them.
- The effect fades. Women's curves rise, then drift back, and are still falling at t = 10.
- At `κ = 0.5`, the platform's error on women's current opinions dips to about 0.24 around t ≈ 3, against 0.69 without steering. By the end, the error against original opinions is the same in every condition.

**Social meaning**
- A platform can shift a group's views without touching any content, just by changing who that group meets.
- It only works if the platform treats the group differently from everyone else. Nudging everyone the same way does nothing, so being able to identify a group is what gives the platform this power.
- Steering one group moves the people around it too, so side effects reach groups nobody meant to touch.
- A one-off nudge does not stick. A lasting shift would take continuous steering.
- For a while, steering makes the platform look more accurate about the people it steered. That is the self-fulfilling pattern, produced on purpose. In these runs it does not last.

**Limits**
The seed bands for `κ = 0.5` are wide, so the ordering of conditions is more reliable than the exact values. The final numbers capture an effect still in decline, not an end state. It is unverified whether the error columns use the steered or the unsteered estimate, and that changes how they should be read.

---

## Open issues and next runs

| Issue | Why it matters | Next step |
|---|---|---|
| No control for the error curves | Without one, the self-fulfilling signature cannot be attributed to the recommender. | Record the predictive estimate under the random and perfect platforms too, as an observer that does not affect matching, and compare the error curves. |
| Result cache ignores config defaults | After `K` changed from 3.0 to 1.5, a rerun quietly reloaded the old results. | Clear `results/` after any change to `sfp/config.py`, or add the resolved parameters to the cache key in `sfp/runner.py`. |
| Numerical warnings | Divide-by-zero and overflow warnings from the matrix product in `sfp/dynamics.py:55` appear on every run. The outputs were finite. | Run once with `np.seterr(all="raise")` to see whether a run actually blows up. |
| Untested explanations | Loudness drives the random-partners result. The anchor holds women in place. The anchor undoes steering. | Run random partners at `ρ = 1`, the Experiment 2 sweep at `s < 1`, and steering with a longer `T`. |
| Small samples, provisional parameters | 5, 3 and 3 seeds. Baseline still marked provisional. | Agree the baseline as a group, then rerun all three with more seeds before quoting numbers in the report. |

---

"Men" and "women" here stand for a louder group starting on the positive side and a quieter group starting on the negative side. Real differences in activity and opinion are not this clean.

References: Baumann et al. (2020), *Phys. Rev. Lett.* 124, 048301 · Pierson (2015), CSCW · Khosrowi et al. (2025), FAccT · Friedkin & Johnsen (1990), *J. Math. Sociol.*
