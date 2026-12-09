"""Unit tests for stochstruct package-level exports."""

from __future__ import annotations

import stochstruct
from stochstruct.distribution import Distribution, DistributionSpec
from stochstruct.sampler import Sampler
from stochstruct.schema import Schema
from stochstruct.struct import Struct


def test_package_all_and_exports() -> None:
    assert stochstruct.__all__ == [
        "Schema",
        "Struct",
        "DistributionSpec",
        "Distribution",
        "Sampler",
    ]
    assert stochstruct.Schema is Schema
    assert stochstruct.Struct is Struct
    assert stochstruct.DistributionSpec is DistributionSpec
    assert stochstruct.Distribution is Distribution
    assert stochstruct.Sampler is Sampler
