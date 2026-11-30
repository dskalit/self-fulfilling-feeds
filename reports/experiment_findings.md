# Self-Fulfilling Prophecies and Gender Bias in Recommender Systems

## Executive summary

This project tests whether an opinion recommender can change users' views because
some users are observed less often, even when the algorithm never uses gender as
an input. The team built a synthetic agent-based model in which posting activity
is unequal, estimates are based on noisy observations, and recommendations affect
who interacts with whom.

The simulations do **not** show an accidental self-fulfilling effect in which
women's opinions are pulled toward men's by the activity gap alone. In the
predictive-platform experiment, men's mean opinion instead moves about 0.21
toward women's relative to a perfect recommender, while women's mean changes
little. A separate, deliberately targeted steering experiment does move women's
opinions: strong steering shifts their final mean about 0.39 toward men's, and
also makes the platform look more accurate about the group it moved. Applying
the same steering to everyone has no effect.

These are results from a simplified simulation, not measurements of real
platforms or real people. The runs show what the model can produce, not how often
it happens in practice.

## Research question

Can a platform's recommendation process shape the opinions of a quieter group
through unequal observation and exposure, without directly using group
membership?

The motivating example is gender and online commenting. Pierson (2015) reports
that women were 44% of New York Times readers but wrote about 25% of comments.
The model uses this as motivation for unequal activity; it does not treat the
historical figures as representative of today's platforms.

The project separates three questions:

1. How do random contact, perfect opinion matching, and matching from platform
   estimates change the groups' opinions?
2. Does unequal activity combined with pooling pull the quieter group toward the
   louder group?
3. What happens if the platform deliberately nudges estimates toward a target?

## Model and method

The simulation contains 1,000 synthetic agents: 44% women and 56% men. Initial
opinions are drawn from overlapping distributions centered at -0.25 for women
and +0.25 for men, with standard deviation 0.3 and values clipped to [-1, 1].
Activity follows a power-law distribution. Women's activity is divided by the
activity-gap parameter rho; at the baseline rho = 2.4, men post about 2.4 times
as often per reader. In the synthetic population, women therefore contribute
about 24.8% of observations.

At each time step, each agent is active with probability equal to its activity.
The platform sees active agents' opinions with noise and updates its estimates.
Each active agent contacts 10 others, preferring similar opinions. Under the
predictive platform, similarity is based on estimated opinions rather than true
opinions. Contacts influence agents' true opinions, and a contact influences
back with probability 0.5. The interaction network is redrawn each step.

Opinion change builds on Baumann et al. (2020), with an anchor to each agent's
original opinion from Friedkin and Johnsen (1990):

```text
dx_i/dt = -x_i + s * theta_i + K * sum_j A_ij(t) * tanh(alpha * x_j)
```

The baseline uses 1,000 agents, 1,000 steps of dt = 0.01 (T = 10), K = 1.5,
alpha = 3, anchor s = 1, homophily beta = 3, 10 contacts per active agent, and
pooling strength lambda = 5. With this pooling rule, after five observations an
agent's own mean and the population mean have equal weight.

The three experiments use different sample sizes: Experiment 1 averages five
seeds; Experiments 2 and 3 average three runs. All values below are model
outputs, not estimates of real-world effect sizes.

## Findings

### Experiment 1: baseline platform comparison

The same five populations were run with random partners (no recommender),
perfect matching on true opinions, and the predictive platform that matches on
estimated opinions.

![Experiment 1: opinion trajectories and prediction error for all three platforms](../figures/exp_baseline.png)

*Figure 1. Mean opinion trajectories for men and women under random contact,
perfect matching, and predictive matching; the fourth panel shows prediction
error for the predictive platform. Shading indicates variation across five
seeds.*

| Platform | Mean men at T=10 | Mean women at T=10 | Opinion gap | Extremity | Positive opinions |
|---|---:|---:|---:|---:|---:|
| Random partners | +0.846 | +0.220 | 0.63 | 0.613 | 88% |
| Perfect matching | +0.784 | -0.495 | 1.28 | 0.907 | 53% |
| Predictive platform | +0.558 | -0.489 | 1.05 | 0.854 | 50% |

Perfect matching produced the largest separation: the final gap was about twice
the gap under random contact (1.28 versus 0.63). The predictive platform landed
between them. Relative to perfect matching, men's final mean was about 0.23
lower; women's final mean was only 0.006 higher, within the reported seed
spread. Under random contact, both groups drifted positive and women crossed
zero around t = 2.

For the predictive platform, error against current opinions peaked near 0.55
around t = 2 and fell to about 0.33. Error against original opinions rose to
about 0.53 and levelled off. The falling current-opinion error is **not evidence
that recommendations caused opinions to move toward predictions**: opinions
also change in the no-recommender condition, and the experiment did not record
the same prediction estimate as a non-intervening observer in the control
conditions.

### Experiment 2: unequal activity and pooling

This experiment varied the activity gap rho from 1 to 3 and the pooling strength
lambda from 0 to 20. Each cell compares the predictive platform with perfect
matching on the same population; three runs were averaged per cell.

![Experiment 2: opinion shifts across activity-gap and pooling settings](../figures/exp_unintentional_bias.png)

*Figure 2. Difference in final group means between predictive and perfect
matching. Positive values indicate movement toward the other group's starting
side. Each heatmap has its own colour scale; compare values, not shades, across
panels.*

The predicted effect on women was not observed. Women's mean opinion stayed
close to its perfect-matching outcome. The larger effect was on men: at the
baseline rho = 2.4 and lambda = 5, men's final mean was about 0.21 closer to
women's than under perfect matching. Across the sweep, this pull grew as both
the activity gap and pooling increased, reaching about 0.3 at the strongest
settings. With no pooling (lambda = 0), the effect was approximately zero at
every activity gap.

The proposed mechanism is indirect. Men post more, so most observations come
from them; the platform fills gaps in its knowledge of women with the pooled
average. That estimate changes matching: the share of men's contacts with women
rose from about 18% under perfect matching to 21% under the guessing platform.
Men then encounter more dissimilar opinions and become less extreme. In this
model, being less visible to the algorithm does not shift women's average
opinion; it changes the interactions the platform creates around them.

The result depends on both ingredients: an activity gap and a platform that
uses pooled estimates. The small number of runs means fine differences in the
grid should be treated cautiously.

| Sweep result | Women's pull toward men | Men's pull toward women |
|---|---:|---:|
| No pooling (lambda = 0) | Approximately 0 across activity gaps | Approximately 0 across activity gaps |
| Baseline (rho = 2.4, lambda = 5) | Approximately 0 | Approximately +0.2 |
| Strongest tested gap and pooling (rho = 3, lambda = 20) | At most about +0.06 | Up to about +0.3 |

### Experiment 3: deliberate steering

The platform's estimates were nudged toward a positive target (+1), either for
women only or for everyone. It changed whom agents met; it did not edit posts or
opinions directly. Steering strength was kappa = 0.25 (weak) or 0.5 (strong),
with three runs per condition.

![Experiment 3: opinion trajectories and prediction errors under targeted and untargeted steering](../figures/exp_steering.png)

*Figure 3. Mean opinions and prediction errors over time. Targeted steering
changes women's trajectory; steering everyone produces a trajectory close to
the no-steering baseline. Shading indicates variation across three runs.*

| Condition | Women's final shift toward men | Result |
|---|---:|---|
| No steering | 0 | Women's mean ends near -0.49 |
| Target women, weak (kappa = 0.25) | about +0.21 | Partial movement toward zero |
| Target women, strong (kappa = 0.5) | about +0.39 | Women's mean ends near -0.10 |
| Steer everyone | about 0 | Matching order is unchanged |

The strong push moved women's mean close to zero during the run, but the effect
partly wore off by the end. Men also moved about 0.14 toward women, showing a
spillover beyond the targeted group. Steering everyone equally did nothing:
the same agents remained closest to one another, so the matching pattern did not
change.

During strong steering, prediction error against women's current opinions fell
to roughly 0.24, compared with a peak near 0.69 without steering. This is a
self-fulfilling-like result under **deliberate, group-specific intervention**:
the platform changes interactions, opinions move, and its estimates appear more
accurate for the people it moved. It is not evidence that the unintended
activity-gap effect in Experiment 2 does the same thing. Error against original
opinions is a different measure and does not improve in the same way.

## Interpretation

The experiments support three bounded conclusions:

1. **Personalisation can divide.** Perfect opinion matching produced the largest
   separation in this model; noisy estimates reduced that split.
2. **Unequal data alone did not move the quieter group's average.** With the
   tested parameters, the larger unintended opinion shift was among men, toward
   women's opinions.
3. **Targeted matching can move opinions.** Deliberately changing the
   recommendations shown to one group shifted that group's opinions and made
   the platform appear more accurate about it. A uniform nudge did not.

Consequently, the answer to the project's title question is qualified: the
simulation demonstrates a mechanism for an intentionally induced
self-fulfilling pattern, but does not establish an accidental one caused by
unequal activity alone.

## Limitations and next steps

- **Synthetic people and one opinion dimension.** Real users hold many views,
  assess source credibility, and may ignore recommendations.
- **Simplified platform.** Real systems rank and filter content and optimize
  objectives such as engagement; those design choices may change who is
  exposed or influenced.
- **Small samples.** Results average only three to five runs. Small differences
  may be noise, so larger seed counts are needed.
- **Causal attribution of prediction error.** Record the same estimates as a
  non-intervening observer under random and perfect matching to test whether
  apparent accuracy gains are caused by the recommendation loop.
- **Generalisation.** Test longer time horizons, multiple topics, groups beyond
  gender, and eventually compare the model with real recommendation data.

## References

- Baumann, F., Lorenz-Spreen, P., Sokolov, I. M., & Starnini, M. (2020).
  Modeling echo chambers and polarization dynamics in social networks.
  *Physical Review Letters, 124*(4), 048301.
  https://doi.org/10.1103/PhysRevLett.124.048301
- Friedkin, N. E., & Johnsen, E. C. (1990). Social influence and opinions.
  *Journal of Mathematical Sociology, 15*(3-4), 193-206.
  https://doi.org/10.1080/0022250X.1990.9990069
- Khosrowi, D., Ahlers, M., & van Basshuysen, P. (2025). When predictions are
  more than predictions: Self-fulfilling performativity and the road towards
  morally responsible predictive systems. In *Proceedings of the 2025 ACM
  Conference on Fairness, Accountability, and Transparency (FAccT '25)*.
  https://doi.org/10.1145/3715275.3732072
- Pierson, E. (2015). Outnumbered but well-spoken: Female commenters in the
  New York Times. In *Proceedings of the 18th ACM Conference on Computer
  Supported Cooperative Work & Social Computing (CSCW '15)* (pp. 1201-1213).
  https://doi.org/10.1145/2675133.2675134

---

This report is based on the 30 November 2026 presentation, *Self-Fulfilling
Prophecies and Gender Bias in Recommender Systems*. It intentionally contains
no group-member photographs.
