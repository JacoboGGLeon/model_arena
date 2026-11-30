"""Inclusive host wall times for one stage subprocess."""

from collections import Counter
from functools import wraps
from time import perf_counter

seconds = Counter()
calls = Counter()


def timed(name):
    def decorate(function):
        @wraps(function)
        def measured(*args, **kwargs):
            start = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                seconds[name] += perf_counter() - start
                calls[name] += 1

        return measured

    return decorate
