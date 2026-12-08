# mabyduck-live

Python client for **Mabyduck live experiments**—continuous human evaluation loops where you launch an experiment first, push slates on the fly as your model generates them, and receive rater answers seconds later via `poll()`.

Because raters are always served the newest slates in the queue, human feedback stays on-policy as your model updates.

> **Beta access:** Live experiments are currently enabled per project. If `launch_live_experiment()` fails with `Strategy 'live' is not supported`, or `default_rater_pool()` reports no available crowd pool for your project, contact Mabyduck to enable live experiments and crowd pool access.

## Installation

Requires Python 3.10 or newer.

Install directly from GitHub:

```bash
pip install git+https://github.com/mabyduck/mabyduck-live.git
```

Or copy the `mabyduck/` directory into your project and install its only dependency:

```bash
pip install requests
```

## Authentication

Set your API key and project ID as environment variables:

```bash
export MABYDUCK_API_KEY="your-api-key"
export MABYDUCK_PROJECT="your-project-id"
```

Then instantiate the client with no arguments:

```python
import mabyduck

client = mabyduck.Client()
```

Or pass credentials explicitly:

```python
client = mabyduck.Client(
    api_key="your-api-key",
    project_id="your-project-id",
)
```

`base_url` defaults to `MABYDUCK_API_URL`, then `https://api.mabyduck.com`.

## Quickstart

[`example.py`](example.py) runs a complete live pairwise image experiment with autoscaling:

```python
import time
from pathlib import Path

import mabyduck

client = mabyduck.Client(
    api_key='API_KEY',
    project_id='PROJECT_ID',
)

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

dirs = [d for d in Path('images').iterdir() if d.is_dir()]

for idx, dir in enumerate(dirs):
    experiment.push(
        mabyduck.Slate(
            dir / 'model_a.png',
            dir / 'model_b.png',
            id=idx,
        )
    )

while experiment.pending:
    for answer in experiment.poll():
        print(
            answer['id'],
            {
                rating['condition']: rating['score'] for rating in answer['ratings']
            }
        )

    time.sleep(5)

experiment.abort()
```

### Running `example.py`

1. Place one pair of images per prompt under `images/<prompt>/model_a.png` and `images/<prompt>/model_b.png`.
2. Replace `'API_KEY'` and `'PROJECT_ID'` in `example.py` (or remove those arguments and set `MABYDUCK_API_KEY` and `MABYDUCK_PROJECT`).
3. Run:

```bash
python example.py
```

Each printed line shows the slate's `id` and a mapping from each stimulus's condition label (its filename stem) to the score assigned by the rater, for example:

```text
0 {'model_a': 1.0, 'model_b': -1.0}
1 {'model_a': -1.0, 'model_b': 1.0}
```

You can watch or manually abort a running experiment in the web app at `experiment.url`.

## Sessions, autoscaling, and cost

Live experiments recruit raters into time-boxed paid sessions:

- `session_minutes` sets the length of each session (default `10`, maximum `30`). Mabyduck pays each rater for a full session.
- After launch, the first rater typically arrives in **1–7 minutes**. Sessions of around 10 minutes are recommended so recruitment latency is amortized over useful rating work.

### Autoscaling (recommended)

Pass `autoscale=mabyduck.Autoscale(...)` to add sessions automatically as unrated slates pile up:

```python
experiment = client.launch_live_experiment(
    type='pairwise_image',
    name='Autoscaled run',
    question='Which image do you prefer?',
    session_minutes=10,
    autoscale=mabyduck.Autoscale(
        max_sessions=20,
        drain_minutes=5.0,       # default: 5.0
        seconds_per_slate=None,  # default: historical mean for the experiment type
    ),
)
```

How autoscaling works:

- **Launch:** Opens `2` sessions at launch by default (or `min(2, max_sessions)`), unless you pass a smaller or larger `sessions` value (up to `max_sessions`).
- **Staffing checks:** Once per minute, the client computes a target number of raters to clear the waiting queue within `drain_minutes`:
  ```text
  target_raters = ceil(waiting_slates * seconds_per_slate / (drain_minutes * 60))
  ```
  `seconds_per_slate` starts from Mabyduck's historical mean for the experiment type (e.g. `12` s for `pairwise_image`, `21` s for `pairwise_video`, `30` s for `pairwise_audio`, or `20` s otherwise) and adapts to measured rater times.
- **Safety caps:** Target raters are capped at `100`, new sessions at `10` per check, untaken sessions at `10`, and total sessions over the entire run at `max_sessions`. Because you pay per session, your maximum spend is bounded by `max_sessions` × the price per session.
- **Concurrent raters:** Leave `concurrent_raters` unset when using `autoscale`; the client sets it to `min(max_sessions, 100)`.
- **Observability:** Inspect `experiment.staffing` for the latest check (`waiting`, `seconds_per_slate`, `needed`, `covered`, `sessions`, `untaken`, `added`, `lead_seconds`, `held`, `stopped`). Enable `INFO` logging for the `mabyduck` logger to log each check and session purchase with its price.

### Fixed sessions

Instead of autoscaling, you can specify a fixed number of sessions at launch:

```python
experiment = client.launch_live_experiment(
    type='pairwise_image',
    name='Fixed run',
    question='Which image do you prefer?',
    sessions=10,
    concurrent_raters=5,  # enforced on Prolific pools; defaults to platform maximum
)
```

### Aborting and refunds

Always call `experiment.abort()` when your run is finished:

```python
experiment.abort()
```

- Until `abort()` is called, Mabyduck keeps filling untaken sessions with raters even if no slates are queued.
- `abort()` stops autoscaling, stops filling untaken sessions, and **refunds untaken sessions**.
- Raters already mid-session finish rating queued slates until their sessions end. `poll()` continues returning their answers for up to `1.5 * session_minutes`, then raises `mabyduck.Error`.

> **Note on `close()` / context managers:** `experiment.close()` (or exiting a `with client.launch_live_experiment(...) as experiment:` block) stops autoscaling, waits for queued uploads to finish, and stops the answer feed—it does **not** abort the experiment. Call `experiment.abort()` if you want untaken sessions cancelled and refunded.

## Slates and stimuli

Construct each rating item with `mabyduck.Slate`:

```python
slate = mabyduck.Slate(
    'path/to/model_a.png',
    'path/to/model_b.png',
    id='prompt-42',
    reference='path/to/reference.png',
    config={'question': 'Which image matches the prompt better?'},
    meta={'prompt_id': 42},
    group=0,
)
experiment.push(slate)
```

- **Local files:** Pass `str` or `pathlib.Path` paths. The client reads files immediately during `push()` (so you can overwrite or delete them as soon as `push()` returns) and uploads them in background threads. Supported formats up to **20 MB per file**: `png`, `jpg`, `jpeg`, `gif`, `jp2`, `jxl`, `mp4`, `wav`, `mp3`, `ogg`. Uploaded files are served to raters under random filenames.
- **URLs:** Pass `https://` (or `http://`, `s3://`) URLs to avoid uploading through the API. For `https://` URLs, your host must send **CORS headers** allowing Mabyduck's rating app to fetch the media. Note that raters can inspect a URL's path.
- **Condition labels:** Mabyduck labels each stimulus's rating using its **filename stem** (filename without extension). Every stimulus on a slate must have a distinct stem, or `Slate(...)` raises `ValueError`.
- **Presentation order:** Raters see stimuli in the exact order passed to `Slate(...)`. Shuffle pairs or stimulus order yourself to avoid position bias.
- **`reference`:** Optional file path or URL shown alongside the stimuli when `showReference` is enabled in the experiment config (enabled by default for `pairwise_image`, `pairwise_video`, and `mushra`).
- **`id`:** Optional string or integer identifier returned as `answer['id']`. If omitted, Mabyduck assigns its own numeric ID.
- **`meta`:** Optional plain JSON dict returned under `answer['meta']['extra']`. **Do not put model names, condition names, or blinding-sensitive labels in `meta`**—raters' browsers receive `meta` too.
- **`group`:** Optional integer in `0 <= group < 2**31`. Once a rater receives a slate with a `group`, they only receive slates from that same `group` (or slates with no `group`) for the rest of the experiment.
- **`config`:** Optional per-slate config dict (e.g. `{'question': ..., 'description': ...}`) or config URL that overrides the experiment's settings for that slate.

`experiment.push()` accepts either a single `Slate` or an iterable of `Slate`s and returns a `Future` or `list[Future]`. You can ignore the returned futures, or call `.result()` to raise any upload `mabyduck.Error`. `push()` blocks if more than ~200 MB of encoded files are waiting to upload.

## Polling, `pending`, `cursor`, and resuming

- `experiment.poll()` returns a `list[dict]` of new answers since the previous call without blocking, in rating order. It raises `mabyduck.Error` if the answer feed stops permanently (e.g. after an abort drains or on a fatal API error).
- `experiment.pending` is the count of slates pushed by **this process** whose answers have not yet been returned by `poll()` (and whose uploads have not failed).
- `experiment.cursor` is a resume token covering every answer returned by `poll()` so far.

To resume reading answers after a process restart, save `experiment.id` and `experiment.cursor`, then reattach with `client.live_experiment()`:

```python
experiment = client.live_experiment(experiment_id, since=saved_cursor)

for answer in experiment.poll():
    ...
```

> **Important:** Reattached experiments do **not** autoscale. New slates pushed to a reattached experiment will go unrated once the existing paid sessions end. To keep autoscaling after a restart, launch a new experiment for new slates while continuing to poll the old one for remaining answers.

## Supported experiment types and `config`

Supported `type` values for live experiments:

| Modality | Experiment types |
| --- | --- |
| Image | `pairwise_image`, `acr_image` |
| Video | `pairwise_video`, `acr_video` |
| Audio | `pairwise_audio`, `acr_audio`, `mushra` |

Optional display and pay settings on `launch_live_experiment()`: `title`, `introduction`, `language` (e.g. `'fr'`; defaults to `'en'`), and `hourly_rate_gbp`.

> **Important `config` behavior:** Passing `config={...}` to `launch_live_experiment()` **replaces all default settings** for that experiment type rather than merging with them. Include every option you need (for example, `'showReference': True` if you pass `reference` on your slates). See the Mabyduck experiment docs for each type's full schema—for example, [`pairwise_image`](https://docs.mabyduck.com/experiments/image/pairwise_image/).

## Rater pools and Prolific exclusions

By default, `launch_live_experiment()` calls `client.default_rater_pool(type, language=language)`, which selects the highest-priority available crowd pool for your project matching that experiment type and language (default `'en'`).

You can query the default pool directly or pass an explicit pool ID:

```python
pool_id = client.default_rater_pool('pairwise_image', language='en')

experiment = client.launch_live_experiment(
    type='pairwise_image',
    name='Custom pool run',
    question='Which image do you prefer?',
    rater_pool=pool_id,
    autoscale=mabyduck.Autoscale(max_sessions=10),
)
```

On Prolific pools, you can exclude raters who took part in earlier jobs in the same project:

- `exclude_jobs`: iterable of earlier job IDs (such as `earlier_experiment.job_id`). Mabyduck rejects the launch if an ID is unknown, or if exclusions are used on a filtered Prolific pool.
- `cooldown_days`: look-back window in days (up to `3650`) excluding raters from this project's jobs within that window. Pass `0` or `None` to disable.

```python
experiment = client.launch_live_experiment(
    type='pairwise_image',
    name='Follow-up run',
    question='Which image do you prefer?',
    exclude_jobs=[previous_experiment.job_id],
    cooldown_days=7,
    autoscale=mabyduck.Autoscale(max_sessions=10),
)
```

## Full online RLHF example

For a complete end-to-end online RLHF training loop built on `mabyduck-live`, see [JeremyIV/wine-glass-rlhf](https://github.com/JeremyIV/wine-glass-rlhf).
