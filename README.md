# pstack-hermes-eval

The eval harness and behavioral packs for [iap/pstack-hermes](https://github.com/iap/pstack-hermes). They live here, not in the plugin repository, so a plugin install never sees a test corpus of deliberately hostile strings.

The layout mirrors the plugin repository (`tools/evals/`, `tools/tests/`, `docs/EVALS.md`) so every path and command in the docs stays valid.

## Prerequisites

- Python 3.11 or later.
- A pstack checkout. Set `PSTACK_ROOT` to it. The harness reads its `skills/` tree and the tests assert against it. Without it, the code falls back to this repository root, which holds no skills.
- `hermes` on `PATH` with a configured home for the live golden runs. The deterministic tests do not need it.

## Run

```sh
export PSTACK_ROOT=/path/to/pstack-hermes

# deterministic suite
python3 -m pytest -q

# one live golden case
python3 tools/evals/run.py --model <slug> --arm both --reps 1 --tasks poteto-routing

# installed-user lifecycle smoke (stays in the plugin repository)
```

See `docs/EVALS.md` for every command and `tools/evals/README.md` for the tiers.

## Provenance

Extracted from `iap/pstack-hermes` at its 1.0.4 tree. The packs are pinned, hash-verified snapshots of public datasets, listed in each pack's `manifest.json` with its license.
