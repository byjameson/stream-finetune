# Streamft 1.2.2 — fail-soft CPU SFT rows

Patch release for a real crash on the CPU SFT path.

## Fix

`streamft cpu` filtered SFT rows with a bare list comprehension. A malformed
row raised `ValueError` before the drop report could print. The 1.2.1
changelog claimed `invalid_row` was reported by `streamft cpu`, but that code
path was unreachable.

1.2.2 routes the CPU path through the same `sft_schedule` helper as
`train --sft`, so malformed rows are counted as `invalid_row` and the run
continues. It also prints the same `prompt_mismatch` guidance as the GPU path.

## Verification

```text
python -m pytest tests -q
232 passed
```

- New regression test drives the CPU path with one valid and one malformed row
  and asserts `invalid_row=1` with exit code 0.
- Wheel and sdist pass `twine check`.

## Install

```bash
pip install streamft==1.2.2
```

PyPI: <https://pypi.org/project/streamft/1.2.2/>
Write-up: <https://dev.to/mycute_97b39c4e34027570f9/streamft-122-a-one-line-crash-fix-that-made-a-diagnostic-real-5ah3>
X: <https://x.com/aigokhan/status/2130427476731994539>
LinkedIn: <https://www.linkedin.com/feed/update/urn:li:activity:7536193469015285760/>

## Scope

CPU SFT row filtering only. GPU training was not exercised by this patch.
Evaluation rows are still not fail-soft; a malformed held-out row can abort in
`_eval_masked`. That remains a separate follow-up.
