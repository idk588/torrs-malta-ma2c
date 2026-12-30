# RQ3 compliance sweep: design

Date: 30 Dec 2026. Written before any RQ3 result was seen.

## Question

RQ3 asks for the minimum driver compliance that gives a statistically significant reduction in congestion.

## What is already decided

From the meeting 4 plan (3 Dec 2026):

- a separate script, because the old sweep code (`Evaluator.run_diff_com`) uses Sioux Falls paths and would overwrite RQ1 output;
- one fixed draw per driver. The old code redraws every 5 s, so a driver who refuses once is asked again and real compliance ends up higher than stated;
- 11 compliance levels, 0% to 100% in steps of 10%;
- no routing as the reference, a correction for multiple comparisons, and SUMO rerouting at the same levels for comparison.

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| Fix `run_diff_com` in `utils.py` | Changes a file the RQ2 runs depend on, so a later replicate run would no longer use the same code | Rejected |
| Retrain one policy per compliance level | Shows the best achievable result per level, but costs about 11 training runs (weeks) | Rejected |
| **Separate script that evaluates the trained RQ1 policy at each level** | No training and no change to shared code. The policy was trained at 100% compliance, which is a stated limitation | **Chosen** |

## Definitions

- **Guided drivers:** the vehicles on the four corridors (about 980 of about 3,980 per run, 25%). Background vehicles get no TORRS advice.
- **Compliance p:** the share of guided drivers who follow the advice. Each driver gets one number u in [0, 1), computed from a hash of the seed and the vehicle ID, and complies if u < p. The groups are nested: whoever complies at 30% also complies at 40%. The same drivers comply in every arm.
- A compliant driver follows the advice in force on the corridor's approach edge. The others keep their original route.

## Arms

| Arm | Signals | Who can be rerouted | Levels |
|---|---|---|---|
| `torrs` | MA2C (RQ1, checkpoint-72000) | corridor drivers, by the route agents | 0–100% |
| `sumo_corridor` | fixed-time | corridor drivers, by SUMO rerouting every 60 s | 0–100% |
| `sumo_all` | fixed-time | all drivers, by SUMO rerouting every 60 s | 0–100% |
| `torrs_coin` | MA2C (RQ1) | corridor drivers, by a coin flip instead of the route agents | 100% only |
| `static_shortest` | fixed-time | nobody; corridor drivers start on the route that is faster at free flow | one level |

`sumo_corridor` is the like-for-like comparison with TORRS. `torrs_coin` tests whether the route agents do better than an even split; their choices are close to 50/50. Both are also controls for RQ1.

`static_shortest` was added after a check of the corridors on 30 Dec. In every existing arm the corridor drivers start on route A, but in corridors 2 and 3 route A is the slower one (54 s against 28 s, and 36 s against 16 s at free flow). `fixed_static` is therefore not the static shortest-path assignment that the SOI promises, and part of any rerouting gain comes from leaving a poor default route.

**Reach.** The route agents can only advise a vehicle that is on the corridor's first edge when a 5 s control step falls. That edge is 11 m long in corridor 1 and 20 m in corridor 3, so many drivers pass it unseen. `routing.csv` records who was advised, and the results report the share.

## Seeds

30 seeds: the 10 used for RQ1 and RQ2 (10000–100000) plus 20 new ones (110000–300000). At 100% compliance the known effect is about 13.5 s of travel time, and 10 seeds can only just detect that, so they could not find a threshold below 100%. Base demand (factor 1.00) only.

## Outcome and test, fixed in advance

- **Primary measure:** mean travel time over all inserted vehicles, unfinished trips included (as in RQ1).
- **Secondary measures:** mean waiting time, congested minutes, halted vehicle-hours, completion, mean network speed.
- **Test:** paired t-test against the same arm at 0%, two-sided, alpha 0.05, Holm correction over the 10 levels. Wilcoxon signed-rank is reported next to it.
- **Minimum compliance:** the lowest level where travel time falls significantly and every higher level is significant too. If there is none, the thesis says so.
- **Second reading:** test from 100% downwards and stop at the first non-significant level. No correction is needed for this order.
- Results on the original 10 seeds alone are reported as a sensitivity check.

## Checks before the full run

1. `torrs` at 100%, seed 10000, reproduces the RQ1 evaluation trip by trip.
2. `sumo_all` at 0% and 100%, seed 10000, reproduce the `fixed_static` and `fixed_rerouting` baselines trip by trip.
3. Unit tests for the compliance draw: fixed per driver, nested across levels, the right share, 0% and 100% exact.

## Output

`results/rq3/raw/<arm>/c<level>/<seed>/` holds one run each (not in git). `results/rq3/per_run.csv` and the statistics tables are committed. An interrupted sweep continues where it stopped.

## Limits to state in the thesis

- One trained policy, trained at 100% compliance and base demand.
- Compliance is random and independent of the route offered. Real drivers refuse long detours more often.
- Guided drivers are only about a quarter of the traffic, so 100% compliance is not 100% of vehicles.
