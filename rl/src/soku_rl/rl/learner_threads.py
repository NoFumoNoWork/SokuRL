"""Scope PyTorch CPU parallelism to a synchronous learner phase."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch


@contextmanager
def learner_threads(count: int) -> Iterator[None]:
    """Restore the worker's intra-op thread count before sampling resumes."""
    if type(count) is not int or count < 1:
        raise ValueError("Learner thread count must be a positive integer")

    previous = torch.get_num_threads()
    if count == previous:
        yield
        return

    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(previous)
