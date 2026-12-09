"""Shared strict-type test subclasses for developer unit tests."""

from __future__ import annotations


class IntSub(int):
    """int subclass used to verify strict int type checks."""


class FloatSub(float):
    """float subclass used to verify strict float type checks."""


class StrSub(str):
    """str subclass used to verify strict str type checks."""


class DictSub(dict):
    """dict subclass used to verify strict dict type checks."""


class ListSub(list):
    """list subclass used to verify strict list type checks."""
