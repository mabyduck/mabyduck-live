# mabyduck-live

Python client for **Mabyduck live experiments**—human evaluation loops where you launch an experiment first, push slates as your model generates them, and read rater answers seconds later via `poll()`. Raters always receive the newest slates in the queue so feedback stays on-policy as your model updates.

> **Beta access:** Live experiments are enabled per project. If `launch_live_experiment()` fails with `Strategy 'live' is not supported` or reports no available crowd pool, contact Mabyduck to enable them.

## Installation

Requires Python 3.10+.

```bash
pip install git+https://github.com/mabyduck/mabyduck-live.git
```

Or copy the `mabyduck/` folder into your project and install its only dependency (`pip install requests`).

## Authentication

Set your API key and project ID as environment variables (or pass `api_key` and `project_id` directly to `mabyduck.Client()`):

```bash
export MABYDUCK_API_KEY="your-api-key"
export MABYDUCK_PROJECT="your-project-id"
```

## Quickstart

[`example.py`](example.py) runs a complete live pairwise image experiment with autoscaling:

```python
import time
from pathlib import Path

import mabyduck

client = mabyduck.Client()

experiment = client.launch_live_experiment(
    type='pairwise_image',
    name='Live example',
    question='Which image do you prefer?',
    config={
        'mode': 'side-by-side',
        'scaleToFit': True,
        'allowTie': False,
    },
    autoscale=mabyduck.Autoscale(max_sessions=20),
)

for idx, folder in enumerate(d for d in Path('images').iterdir() if d.is_dir()):
    experiment.push(
        mabyduck.Slate(
            folder / 'model_a.png',
            folder / 'model_b.png',
            id=idx,
        )
    )

while experiment.pending:
    for answer in experiment.poll():
        print(
            answer['id'],
            {r['condition']: r['score'] for r in answer['ratings']},
        )
    time.sleep(5)

experiment.abort()
```

Put one image pair per prompt under `images/<prompt>/model_a.png` and `images/<prompt>/model_b.png`, then run `python example.py`. Each printed line maps the slate's `id` to each stimulus's condition label (its filename stem) and score:

```text
0 {'model_a': 1.0, 'model_b': -1.0}
1 {'model_a': -1.0, 'model_b': 1.0}
```

You can watch or abort a running experiment in the web app at `experiment.url`.

## Sessions, autoscaling, and cost

Raters work in time-boxed paid sessions (`session_minutes`, default `10`, max `30`). You pay for the full session even if the rater waits for slates. After launch, the first rater typically arrives in **1–7 minutes**.

- **Autoscaling (recommended):** Pass `autoscale=mabyduck.Autoscale(max_sessions=20)` (and leave `concurrent_raters` unset). The client opens 2 sessions at launch and adds more as unrated slates pile up, capped at `max_sessions` total sessions.
- **Fixed sessions:** Pass an explicit budget such as `sessions=24` and optionally `concurrent_raters=2` (enforced on Prolific pools).
- **Always call `experiment.abort()` when done:** Until you abort, Mabyduck keeps filling untaken sessions. `abort()` stops recruiting and **refunds untaken sessions**, while raters already mid-session finish their current session.

## Slates and stimuli

In Mabyduck, a **slate** is one unit of work shown to a rater on a single screen—for example, one image in an ACR task, a pair of images in a pairwise comparison, or a set of audio clips in a MUSHRA trial. Each slate you push is rated once.

Build slates with `mabyduck.Slate(*stimuli, id=..., reference=..., meta=...)` and send them with `experiment.push()`, which accepts a single `Slate` or a list of slates and uploads files in the background without blocking.

Key things to know:

- **Files or URLs:** Pass local file paths (up to 20 MB per file; common image, audio, and video formats) or `https://` URLs (your host must allow CORS).
- **Condition labels:** Mabyduck labels each stimulus's rating with its filename stem, so stimuli on the same slate must have distinct stems.
- **Shuffle pairs yourself:** Raters see stimuli in the exact order passed to `Slate(...)`.
- **Keep `meta` blinded:** Optional JSON `meta` comes back under `answer['meta']['extra']`, but raters' browsers receive it too—don't put model or condition names in it.

## Polling and resuming

- `experiment.poll()` returns new answers since the last call without blocking.
- `experiment.pending` tracks how many slates pushed by this process are still awaiting answers.
- To resume after a restart, save `experiment.id` and `experiment.cursor`, then call `client.live_experiment(experiment_id, since=saved_cursor)`. Reattached experiments do not autoscale.

## Supported experiment types and `config`

| Modality | Experiment types |
| --- | --- |
| Image | `pairwise_image`, `acr_image` |
| Video | `pairwise_video`, `acr_video` |
| Audio | `pairwise_audio`, `acr_audio`, `mushra` |

Passing `config={...}` **replaces all default settings** for that experiment type rather than merging with them, so include every UI option you need. See the Mabyduck experiment docs (e.g. [`pairwise_image`](https://docs.mabyduck.com/experiments/image/pairwise_image/)) for each type's options.

## More options

The docstrings in [`mabyduck/`](mabyduck/) cover additional options including custom rater pools (`rater_pool`, `default_rater_pool()`), Prolific rater exclusions (`exclude_jobs`, `cooldown_days`), rater grouping (`group`), per-slate `config` overrides, and autoscaler tuning (`drain_minutes`, `experiment.staffing`).

## Full online RLHF example

For a complete end-to-end online RLHF training loop built on `mabyduck-live`, see [JeremyIV/wine-glass-rlhf](https://github.com/JeremyIV/wine-glass-rlhf).
