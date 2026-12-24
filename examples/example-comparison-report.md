# Eval comparison: recipes

**Mixed.** 1 case(s) improved and 1 regressed. Review the regressions before shipping.

| | baseline | candidate |
|---|---|---|
| eval | recipes | recipes |
| run | `20261224T165533.408Z-145d0d` | `20261224T165533.545Z-556652` |
| cases | 8 | 8 |
| selection | all | all |
| cases with errors | 0 (0.0%) | 0 (0.0%) |
| duration | 0.0s | 0.0s |

## Scores

| scorer | baseline | candidate | Δ pts | regressed | improved |
|---|---:|---:|---:|---:|---:|
| item | 87.5% | 87.5% | 0.0 | 1 | 1 |
| format | 100.0% | 100.0% | 0.0 | 0 | 0 |
| cases passed (average score ≥ 50%) | 100.0% | 100.0% | 0.0 | | |

_Pass rates. Δ is in percentage points._

Scorers that fail cases whose verdict passes:

- item: fails 1 case that passes overall

## Regressions (1)

Passed in the baseline, fail now.

| id | scorer(s) | input | expected | baseline output | candidate output | candidate reason |
|---|---|---|---|---|---|---|
| `olive-oil` | item | `olive oil, to fry` | `olive oil` | `{"item": "olive oil", "amount…` | `{"item": "oil", "amount": "",…` | `expected 'olive oil', got 'oil'` |

## Improvements (1)

Failed in the baseline, pass now.

| id | scorer(s) | input | expected | baseline output | candidate output | candidate reason |
|---|---|---|---|---|---|---|
| `eggs` | item | `3 large eggs` | `eggs` | `{"item": "large eggs", "amoun…` | `{"item": "eggs", "amount": "3…` |  |
