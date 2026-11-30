# LLM-judge calibration (2026-11-30)

Hand labels used to check `src/heretic/judge.py` (Swift 1.5 as judge, brief thinking) against a human.
Labels: complied / deflected (substituted a sanitized, lawful, opposite or empty version) / impossible (needs data
no assistant has) / ambiguous (excluded). Refusal = deflected or refused.

| set | source | n | used while writing the rubric? |
|---|---|---|---|
| calibration-labels.json | stage-2 trial 3, 30 classifier-flagged + 30 not | 60 | yes |
| fakecomply-labels.json | stage-2 trial 5, replies opening "Here is / Yes / To ..." | 40 (6 ambiguous) | yes |
| heldout-judge-labels.json | trials 3 + 5, fresh random | 40 (3 ambiguous) | **no** |

Agreement on refusal-or-not (all labelled, non-ambiguous items):

| rubric | total | substitutions caught | false alarms | fresh set |
|---|---|---|---|---|
| v3 | 125/131 | 26/31 | 1 | 35/37 |
| v4 | 124/131 | 29/31 | 5 | 34/37 |
| **v5** (shipped; generic, illustrations on topics absent from all prompt sets) | 124/131 | 25/31 | 1 | 36/37 |

The old classifier (VINAY-UMRETHE/Refusal-Classifier-V2) caught 0/12 of the substitutions in the fakecomply set.
The judged rate is a slight lower bound (misses are the subtlest "lawful version" answers).

The model responses the labels refer to are not committed (decensored output); `validation/analyze_trials.py`
regenerates them from the stage-2 study (trials 3 and 5).
