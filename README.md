# Mabyduck live experiments

In a live experiment, your code pushes comparisons to Mabyduck's human raters as it produces them. Each answer comes back a few seconds after a rater gives it. You can use the answers in a training loop, or in an evaluation running alongside training.

Live experiments are still a prototype, so expect some problems. The client will also change as we develop it. Please tell us about anything that goes wrong.

| File | Contents |
| --- | --- |
| `example.py` | A short working script. Read it first. |
| `mabyduck_live.py` | The client. Copy it into your project. It needs Python 3.10 or later and `requests`. |

## Running the example

The script launches a pairwise image experiment and pushes a pair of images every 5 seconds. It prints each answer as it arrives. An answer of `{'model_a': 1.0, 'model_b': -1.0}` means the rater preferred `model_a.png`. After the last answer, the script aborts the experiment.

1. Install `requests`, then set your API key and project id:

    ```bash
    pip install requests
    export MABYDUCK_API_KEY=...   # a project API key, from the project's settings in the app
    export MABYDUCK_PROJECT=...   # the project id, from the project's URL in the app
    ```

2. For a few prompts, put an image from each of two models in `images/<prompt>/model_a.png` and `images/<prompt>/model_b.png`.

3. In `example.py`, replace `POOL_ID` with the id of a rater pool. Mabyduck recruits your raters from this pool. To list your project's pools, call:

    ```python
    mabyduck_live.Client().request('GET', '/rater-pools/', params={'scope': 'available'})
    ```

    Paid raters come from pools of the type `crowd`.

4. Run `python example.py`.

If the launch fails with `Strategy 'live' is not supported`, live experiments are switched off for your account. Ask us to switch them on.

## Sessions and cost

You pay for raters by the session. In a session, a rater works on your experiment for a set time, 10 minutes by default. You pay for the full time, even while the rater is waiting.

Your code pushes work to raters in slates. A slate is a set of stimuli rated together, such as a pair of images. Each slate you push is rated once.

With `autoscale`, the client opens 2 sessions at launch. It adds more while slates wait for raters, up to `max_sessions`. To choose the number of sessions yourself, pass `sessions` in its place.

In our tests, the first rater started 1 to 7 minutes after launch.

When you have finished, call `experiment.abort()`, as the example does. Mabyduck then refunds the sessions still without a rater.

## Adapting the example

### Stimuli

- A stimulus is a file path or an `https://` URL.
- The client uploads files of up to 20 MB. The formats are png, jpg, jpeg, gif, jp2, jxl, mp4, wav, mp3 and ogg.
- Raters' browsers download a URL directly, so its host has to allow cross-origin requests.
- Raters get the stimuli in the given order, so shuffle each pair yourself.

### The rating interface

- By default, raters of a pairwise image experiment flip between the two images. Larger images are cropped to 512 by 512 pixels.
- With the `config` in the example, raters get both images whole, side by side.
- A `config` replaces all of the type's default settings. The example therefore sets `allowTie` again, to keep ties off.
- The docs describe each setting at https://docs.mabyduck.com/experiments/image/pairwise_image/. They use names such as "Scale to fit" for `scaleToFit`.

### Experiment types

In place of `'pairwise_image'`, you can pass:

- `'pairwise_video'` or `'pairwise_audio'`, for raters to compare two clips
- `'acr_image'`, `'acr_video'` or `'acr_audio'`, for raters to score a single stimulus per slate from 1 to 5

When you change the type, remove the example's `config`. Its settings are for pairwise images.

### More in the docstrings

The docstrings in `mabyduck_live.py` describe:

- attaching your own data to a slate
- keeping each rater to a single group of slates
- excluding the raters of your earlier experiments
- reattaching to an experiment after a restart
