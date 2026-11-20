"""A client for Mabyduck live experiments.

With `autoscale`, the client adds paid sessions for raters as unrated slates pile up.
Start from example.py, a working script.

When you are done, call `experiment.abort()`. Mabyduck then refunds the untaken sessions. Until
then, it keeps filling them with raters, even when no slates are left to rate.

The code is in four modules:

- `client`: `Client`, which calls the API, launches experiments and reattaches to them.
- `experiment`: `Slate` and `LiveExperiment`, which uploads slates and reads answers.
- `autoscale`: `Autoscale` and the staffing checks, which add sessions.
- `errors`: `Error`.
"""

from .autoscale import Autoscale
from .client import Client
from .errors import Error
from .experiment import LiveExperiment, Slate

__version__ = '0.3.2'
__all__ = ['Autoscale', 'Client', 'Error', 'LiveExperiment', 'Slate']
