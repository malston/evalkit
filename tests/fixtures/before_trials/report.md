# Eval report: words

> ⚠ **Don't trust these scores yet.** 2 of 5 cases (40.0%) had errors, above the 5% limit. So many errors often share one cause, such as an expired key or a bug in the task or a scorer. Find it before you use the scores. See **Errors** below.

> ⚠ signed failed all 4 cases whose task ran: possible scorer bug. Check the scorer before reading its pass rate as answer quality.

- **Run:** `20261223T194534.436Z-2e42eb` (2026-12-23T19:45:34+00:00, 0.0s, p50 0.00s, p95 0.00s)
- **Dataset:** words, 5 cases, fingerprint `3e03018fa54a`
- **Selection:** tagged smoke
- **Cases passed:** 3 of 5 (60.0%), rule: average score ≥ 50%
- **Errors:** 2 cases (40.0%); 1 in the task, 1 in scorers

## Scores

| scorer | pass rate | mean | passed | scorer errors |
|---|---:|---:|---:|---:|
| exact_match | 60.0% | 60.0% | 3/5 | 0 |
| contains | 60.0% | 60.0% | 3/5 | 0 |
| short | 40.0% | 40.0% | 2/5 | 1 |
| signed | 0.0% | 0.0% | 0/5 | 0 |

## By tag

| tag | cases | exact_match | contains | short | signed |
|---|---:|---:|---:|---:|---:|
| color | 3 | 66.7% | 66.7% | 33.3% | 0.0% |
| number | 2 | 50.0% | 50.0% | 50.0% | 0.0% |
| smoke | 5 | 60.0% | 60.0% | 40.0% | 0.0% |

## Errors (2 cases)

Grouped by where they happened and what they say. A task error zeroes every score for its case and a scorer error zeroes that scorer's score, but a judge whose samples partly failed keeps the average of the samples that worked.

| cases | where | error | example ids |
|---:|---|---|---|
| 1 | short | `scorer error: KeyError: 'length'` | `unscored` |
| 1 | task | `RuntimeError: upstream closed the connection` | `crashes` |

## Failing `exact_match` (1)

| id | input | expected | output | reason |
|---|---|---|---|---|
| `regresses` | `regresses` | `red` | `no idea` | `expected 'red', got 'no idea'` |

## Failing `contains` (1)

| id | input | expected | output | reason |
|---|---|---|---|---|
| `regresses` | `regresses` | `red` | `no idea` | `'red' not found in output` |

## Failing `short` (2)

| id | input | expected | output | reason |
|---|---|---|---|---|
| `regresses` | `regresses` | `red` | `no idea` |  |
| `unscored` | `unscored` | `green` | `green` | `scorer error: KeyError: 'length'` |

## Failing `signed` (4)

| id | input | expected | output | reason |
|---|---|---|---|---|
| `steady` | `steady` | `blue` | `blue` | `no full stop` |
| `regresses` | `regresses` | `red` | `no idea` | `no full stop` |
| `improves` | `improves` | `seven` | `seven` | `no full stop` |
| `unscored` | `unscored` | `green` | `green` | `no full stop` |
