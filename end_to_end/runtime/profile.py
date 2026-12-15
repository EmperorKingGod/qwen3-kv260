from collections import defaultdict
from contextlib import contextmanager, nullcontext
from time import perf_counter_ns


def measure(profile, stage):
    return nullcontext() if profile is None else profile.measure(stage)


class Profile:
    def __init__(self):
        self.calls = defaultdict(int)
        self.elapsed_ns = defaultdict(int)

    @contextmanager
    def measure(self, stage):
        start = perf_counter_ns()
        yield
        self.elapsed_ns[stage] += perf_counter_ns() - start
        self.calls[stage] += 1

    def report(self):
        return {stage: {"calls": n, "total_ms": self.elapsed_ns[stage] / 1_000_000}
                for stage, n in self.calls.items()}
