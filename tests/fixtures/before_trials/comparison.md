# Eval comparison: words

**Mixed.** 1 case(s) improved and 1 regressed. Review the regressions before shipping.

> ⚠ **Don't trust these scores yet.** 2 of 5 cases (40.0%) had errors, above the 5% limit. So many errors often share one cause, such as an expired key or a bug in the task or a scorer. Find it before you use the scores. See **Errors** below.

> ⚠ signed failed all 4 cases whose task ran: possible scorer bug. Check the scorer before reading its pass rate as answer quality.

| | baseline | candidate |
|---|---|---|
| eval | words | words |
| run | `20261223T194534.367Z-51143c` | `20261223T194534.436Z-2e42eb` |
| cases | 5 | 5 |
| selection | tagged smoke | tagged smoke |
| cases with errors | 2 (40.0%) | 2 (40.0%) |
| duration | 0.0s | 0.0s |

## Scores

| scorer | baseline | candidate | Δ pts | regressed | improved |
|---|---:|---:|---:|---:|---:|
| exact_match | 60.0% | 60.0% | 0.0 | 1 | 1 |
| contains | 60.0% | 60.0% | 0.0 | 1 | 1 |
| short | 40.0% | 40.0% | 0.0 | 1 | 1 |
| signed | 0.0% | 0.0% | 0.0 | 0 | 0 |
| cases passed (average score ≥ 50%) | 60.0% | 60.0% | 0.0 | | |

_Pass rates. Δ is in percentage points._

Scorers that fail cases whose verdict passes:

- short: fails 1 case that passes overall
- signed: fails 3 cases that pass overall

## By tag

| tag | cases | exact_match | contains | short | signed |
|---|---:|---:|---:|---:|---:|
| color | 3 | 66.7% (−33.3) | 66.7% (−33.3) | 33.3% (−33.3) | 0.0% (0.0) |
| number | 2 | 50.0% (+50.0) | 50.0% (+50.0) | 50.0% (+50.0) | 0.0% (0.0) |
| smoke | 5 | 60.0% (0.0) | 60.0% (0.0) | 40.0% (0.0) | 0.0% (0.0) |

_Pass rates, with the change in points from the baseline._

## Regressions (1)

Passed in the baseline, fail now.

| id | scorer(s) | input | expected | baseline output | candidate output | candidate reason |
|---|---|---|---|---|---|---|
| `regresses` | exact_match, contains, short | `regresses` | `red` | `red` | `no idea` | `expected 'red', got 'no idea'; 'red' not found in…` |

## Improvements (1)

Failed in the baseline, pass now.

| id | scorer(s) | input | expected | baseline output | candidate output | candidate reason |
|---|---|---|---|---|---|---|
| `improves` | exact_match, contains, short | `improves` | `seven` | `no idea` | `seven` |  |

## Still failing (1)

Cases that fail in the candidate and did not just regress, so likely known issues.

| id | failing scorer(s) | candidate output |
|---|---|---|
| `crashes` | task error | `RuntimeError: upstream closed the connection` |

## Errors (2 cases)

Grouped by where they happened and what they say. A task error zeroes every score for its case and a scorer error zeroes that scorer's score, but a judge whose samples partly failed keeps the average of the samples that worked.

| cases | where | error | example ids |
|---:|---|---|---|
| 1 | short | `scorer error: KeyError: 'length'` | `unscored` |
| 1 | task | `RuntimeError: upstream closed the connection` | `crashes` |
