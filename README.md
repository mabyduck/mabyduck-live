# mabyduck-live

Python client for Mabyduck live experiments: launch a live experiment, push slates as you
produce them, and poll for answers, with raters optionally recruited as slates pile up. The
client is a single module, `mabyduck_live.py`. Start from `example.py`, and read the
docstrings for details.

## Install

It needs Python 3.10 or later and `requests`:

    pip install requests

Then copy `mabyduck_live.py` into your project, or run `pip install .` in this folder.

Set `MABYDUCK_API_KEY` to your API key and `MABYDUCK_PROJECT` to your project's id, or pass
them to `Client()`.

`launch_live_experiment` needs the id of a rater pool. To list the pools your project can use,
with their ids, call:

    mabyduck_live.Client().request('GET', '/rater-pools/', params={'scope': 'available'})

## Status

Live experiments are in production. Autoscaling is in development: it has been tested in four
runs.

- Expect 1 to 7 minutes before the first rater starts.
- Once raters are working, slates are rated in about `drain_minutes`.
- `max_sessions` is your spending limit: every session is a paid shift.
- When you are done, abort the experiment in the app (`experiment.url`); otherwise sessions
  bought late still fill, and their raters are paid.
- An experiment's settings, including its autoscaling, are fixed at launch.

## Tests

    uv run pytest
