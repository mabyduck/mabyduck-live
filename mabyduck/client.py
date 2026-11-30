"""A connection to a Mabyduck project, for calling the API and launching live experiments."""

from __future__ import annotations

import os
import random
import time
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import requests

from .autoscale import (
    DEFAULT_SECONDS_PER_SLATE,
    LAUNCH_SESSIONS,
    MAX_CONCURRENT_RATERS,
    SECONDS_PER_SLATE,
    Autoscale,
)
from .errors import RETRY_STATUSES, Error
from .experiment import LiveExperiment

# The client retries a rate-limited request up to this many times in a row, then gives up.
MAX_RATE_LIMITED = 30
# The client's launch timeout for a new experiment, in seconds.
LAUNCH_WAIT = 120.0
# Mabyduck runs an experiment in this language unless told otherwise.
DEFAULT_LANGUAGE = 'en'
# The client ends an error with this advice when a new experiment may still launch.
CHECK_THE_APP = ('Check it in the app before launching another, and abort it there (free before '
                 'it launches) or reattach to it with live_experiment().')


class Client:
    """A connection to a Mabyduck project.

    Args:
        api_key: The API key. Defaults to `MABYDUCK_API_KEY`.
        project_id: The project id. Defaults to `MABYDUCK_PROJECT`.
        base_url: The API's address. Defaults to `MABYDUCK_API_URL`, then the public API.

    Raises:
        ValueError: The API key or project id is missing from both the arguments and the
            environment.
    """

    def __init__(self, api_key: str | None = None, project_id: str | None = None,
                 base_url: str | None = None):
        self.api_key = api_key or os.environ.get('MABYDUCK_API_KEY')
        if not self.api_key:
            raise ValueError('Pass api_key, or set MABYDUCK_API_KEY.')
        self.project_id = project_id or os.environ.get('MABYDUCK_PROJECT')
        if not self.project_id:
            raise ValueError('Pass project_id, or set MABYDUCK_PROJECT.')
        self.base_url = base_url or os.environ.get('MABYDUCK_API_URL', 'https://api.mabyduck.com')
        # The client shares this session across its threads, to reuse connections.
        self._http = requests.Session()
        self._http.headers['Authorization'] = f'Api-Key {self.api_key}'

    def launch_live_experiment(self, type: str, *, name: str, question: str,
                               rater_pool: str | None = None,
                               session_minutes: float = 10, sessions: int | None = None,
                               concurrent_raters: int | None = None, title: str | None = None,
                               introduction: str | None = None, language: str | None = None,
                               config: dict | None = None, hourly_rate_gbp: float | None = None,
                               exclude_jobs: Iterable[str] | None = None,
                               cooldown_days: int | None = None,
                               autoscale: Autoscale | None = None) -> LiveExperiment:
        """Creates and launches a live experiment. Mabyduck then recruits raters and bills you.

        The client waits up to 2 minutes for the launch, which usually takes a few seconds.

        Args:
            type: The experiment type, such as `'pairwise_audio'`.
            name: The experiment's name in the app.
            question: Raters answer this question by default.
            rater_pool: Mabyduck recruits raters from the pool with this id. Defaults to the
                first pool `default_rater_pool()` returns.
            session_minutes: The length of each session in minutes, at most 30. Defaults to 10.
                Mabyduck pays each rater for a full session.
            sessions: The number of paid sessions to open at launch. With `autoscale`, the
                client opens 2 by default and adds more later, up to `autoscale.max_sessions`.
            concurrent_raters: The limit on concurrent raters, which Mabyduck enforces on
                Prolific pools only. Defaults to Mabyduck's maximum. With `autoscale`, leave it
                unset.
            title: Mabyduck shows this title to raters.
            introduction: Mabyduck shows these instructions to raters before they start.
            language: A code such as `'fr'` for the language of the rating interface and the
                Prolific study. Defaults to English. Write `question`, `title` and
                `introduction` in this language yourself.
            config: The type's interface settings, such as `{'showReference': True}`. They
                replace all of the type's default settings.
            hourly_rate_gbp: Raters' pay per hour, in GBP. Defaults to the platform's rate.
            exclude_jobs: Ids of earlier jobs in this project, such as `LiveExperiment.job_id`.
                On Prolific pools, Mabyduck excludes the raters of these jobs. It rejects the
                launch for an unknown id, or for any exclusion on a filtered Prolific pool.
            cooldown_days: A look-back window in days, up to 3650. Mabyduck also excludes the
                raters of this project's jobs in that window. Pass 0 or None to turn it off.
            autoscale: `Autoscale` settings for adding sessions as slates pile up.

        Returns:
            The launched experiment.

        Raises:
            ValueError: You set neither `sessions` nor `autoscale`, set both `autoscale` and
                `concurrent_raters`, or set `sessions` above `autoscale.max_sessions`.
            Error: The API rejected the experiment, or the experiment did not launch within 2
                minutes, for example because the project is out of credits or over its spending
                limit. When Mabyduck may still launch and bill the experiment, the client says
                so in the error message. Check the app before launching again.
        """
        if rater_pool is None:
            rater_pool = self.default_rater_pool(type, language=language)
        experiment = {'type': type, 'name': name, 'question': question, 'title': title,
                      'introduction': introduction, 'language': language}
        if config is not None:
            # The API keeps a type's settings under the type's name in camel case, such as
            # `pairwiseImage` for `'pairwise_image'`.
            first, *rest = type.split('_')
            experiment['config'] = {first + ''.join(word.capitalize() for word in rest): config}
        # The API calls a session's length `shift_minutes`.
        strategy = {'type': 'live', 'shift_minutes': session_minutes}
        if autoscale is not None:
            if concurrent_raters is not None:
                raise ValueError('Autoscaling decides how many raters work at once; leave '
                                 'concurrent_raters unset.')
            if sessions is None:
                sessions = min(LAUNCH_SESSIONS, autoscale.max_sessions)
            if sessions > autoscale.max_sessions:
                raise ValueError('sessions is more than autoscale.max_sessions.')
            if autoscale.seconds_per_slate is None:
                seconds = SECONDS_PER_SLATE.get(type, DEFAULT_SECONDS_PER_SLATE)
                autoscale = replace(autoscale, seconds_per_slate=seconds)
            # Prolific fixes the limit on concurrent raters at launch, so the client sets it to
            # max_sessions, up to MAX_CONCURRENT_RATERS.
            concurrent_raters = min(autoscale.max_sessions, MAX_CONCURRENT_RATERS)
        elif sessions is None:
            raise ValueError('Set sessions, or use autoscale.')
        if concurrent_raters is not None:
            strategy['concurrent_raters'] = concurrent_raters
        job = {'rater_pool_id': rater_pool, 'num_sessions': sessions, 'launch': True,
               'strategy': strategy, 'hourly_rate_gbp': hourly_rate_gbp,
               'exclude_jobs': list(exclude_jobs) if exclude_jobs is not None else None,
               'cooldown_days': cooldown_days}
        # The API refuses an explicit null for several fields, so the client drops unset ones.
        body = {'experiment': {k: v for k, v in experiment.items() if v is not None},
                'job': {k: v for k, v in job.items() if v is not None}}
        # The client retries this request only on a rate limit, since Mabyduck launches and bills
        # a second experiment if the client resends it after a lost response.
        try:
            data = self.request('POST', '/workflows/create/', body=body, retries=0)
            experiment_id, job_id = data['experiment']['id'], data['job']['id']
        except Error as e:
            if e.status is not None and e.status not in RETRY_STATUSES:
                raise  # The API answered with a refusal.
            raise Error(f'{e}. The experiment {name!r} may have been created anyway; if so, it '
                        'launches and is billed within a few minutes. Look for it by name in the '
                        'app before launching again, and abort it there or reattach to it with '
                        'live_experiment().', e.status) from e
        self._wait_for_launch(experiment_id, job_id)
        return LiveExperiment(self, experiment_id, job_id, autoscale=autoscale,
                              session_minutes=session_minutes)

    def default_rater_pool(self, type: str, *, language: str | None = None) -> str:
        """Finds the crowd pool that an experiment launched without `rater_pool` uses.

        Args:
            type: The experiment type, such as `'pairwise_audio'`.
            language: The experiment's language code, such as `'fr'`. Defaults to English.

        Returns:
            The id of the highest-priority crowd pool open to this project that experiments of
            this type and language can use.

        Raises:
            Error: The project has no such pool, or the request failed.
        """
        params = {'scope': 'available', 'type': 'crowd', 'experiment_type': type,
                  'language': language or DEFAULT_LANGUAGE}
        # The API lists pools by priority, highest first.
        pools = self.request('GET', '/rater-pools/', params=params)
        if not pools:
            raise Error(f'This project has no crowd rater pool for {type!r} experiments in '
                        f'language {params["language"]!r}. Ask Mabyduck to give the project '
                        'access to one, or pass rater_pool.')
        return pools[0]['id']

    def live_experiment(self, experiment_id: str, *, since: str | None = None) -> LiveExperiment:
        """Reattaches to an earlier live experiment, for example after a restart.

        Because the client reattaches without autoscaling, new slates go unrated once the paid
        sessions end. To keep autoscaling after a restart, launch a new experiment for new slates
        and keep reading answers from the old one.

        Args:
            experiment_id: The experiment's id.
            since: An earlier value of `LiveExperiment.cursor`. The client skips answers up to
                it.

        Returns:
            The experiment, reading answers from `since` onwards.

        Raises:
            Error: The experiment has no live job, or the request failed.
        """
        experiment = self.request('GET', f'/experiments/{experiment_id}/')
        jobs = [job for job in experiment['jobs']
                if job['config'].get('strategy', {}).get('type') == 'live']
        if not jobs:
            raise Error(f'Experiment {experiment_id} has no live job.')
        return LiveExperiment(self, experiment_id, jobs[0]['id'], since=since,
                              session_minutes=jobs[0]['config']['strategy']['shift_minutes'])

    def request(self, method: str, path: str, *, body: dict | None = None,
                params: dict | None = None, timeout: float = 60,
                retries: int | None = None) -> Any:
        """Calls the API under this project and retries each failure when a resend is safe.

        The client resends rate-limited requests (HTTP 429) for every method, up to 30 times in
        a row before it raises `Error` with status 429. After dropped connections, timeouts and
        server errors, it resends up to `retries` times, with backoff. The API repeats the action
        of a resent POST, such as adding sessions, so by default the client sends a POST once.

        Args:
            method: The HTTP method.
            path: The path under `/projects/<project_id>`.
            body: A JSON body.
            params: Query parameters.
            timeout: Seconds to wait for a response.
            retries: The number of retries for a failure other than a rate limit. Defaults to 6
                for GET and 0 for other methods.

        Returns:
            The decoded JSON response (an object or a list), or None for an empty body.

        Raises:
            Error: The request failed, or kept failing after its retries.
        """
        if retries is None:
            retries = 6 if method.upper() == 'GET' else 0
        url = f'{self.base_url}/projects/{self.project_id}{path}'
        failures = 0  # Failures so far, excluding rate limits.
        limited = 0  # Rate-limited responses in a row.
        while True:
            try:
                response = self._http.request(method, url, json=body, params=params,
                                              timeout=timeout)
            except requests.RequestException as e:
                error = Error(f'{method} {path}: {e}')
                error.__cause__ = e
            else:
                status = response.status_code
                if response.ok:
                    try:
                        return response.json() if response.content else None
                    except ValueError:
                        # A proxy's error or maintenance page can come back with a 2xx status.
                        error = Error(f'{method} {path}: HTTP {status}, but the response is not '
                                      f'JSON: {response.text[:200]}')
                elif status == 429 and limited < MAX_RATE_LIMITED:
                    wait = _retry_after(response)
                    time.sleep(_backoff(limited) if wait is None else wait + random.random())
                    limited += 1
                    continue
                else:
                    error = Error(f'{method} {path}: HTTP {status}: {response.text[:2000]}',
                                  status)
                    if status not in RETRY_STATUSES:
                        raise error
            if failures >= retries:
                raise error
            limited = 0
            time.sleep(_backoff(failures))
            failures += 1

    def _wait_for_launch(self, experiment_id: str, job_id: str) -> None:
        """Waits while a new experiment's job is pending, then raises if the job did not launch.

        Mabyduck leaves the job as a draft if the project is out of credits or over its spending
        limit.
        """
        path = f'/experiments/{experiment_id}/jobs/{job_id}/'
        deadline = time.monotonic() + LAUNCH_WAIT
        while True:
            try:
                status = self.request('GET', path)['status']
            except Error as e:
                raise Error(f'Experiment {experiment_id} was created, but checking whether it '
                            f'launched failed: {e}. If it is still pending, it may launch later, '
                            f'and is then billed. {CHECK_THE_APP}', e.status) from e
            if status != 'pending':
                break
            if time.monotonic() > deadline:
                raise Error(f'Experiment {experiment_id} has not launched after '
                            f'{LAUNCH_WAIT:.0f} s, but it may still launch, and is then billed. '
                            f'{CHECK_THE_APP}')
            time.sleep(1)
        if status == 'draft':
            raise Error(f'Experiment {experiment_id} did not launch: the project may be out of '
                        'credits or over its spending limit. It is a draft in the app.')
        if status in ('error', 'aborted'):
            raise Error(f'Experiment {experiment_id} did not launch (its status is {status}). '
                        'See it in the app.')


def _backoff(attempt: int) -> float:
    """Returns the wait before the next try, in seconds: about 1, 2, 4, then 8, with jitter."""
    return min(2**attempt, 8) * random.uniform(0.5, 1.5)


def _retry_after(response: requests.Response) -> float | None:
    """Returns the wait in seconds from a response's `Retry-After` header, or None without one."""
    try:
        return max(0.0, float(response.headers['Retry-After']))
    except (KeyError, ValueError):
        return None
