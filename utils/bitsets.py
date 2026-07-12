"""Bitset utilities for encoding/decoding node sets."""

from typing import List

__all__ = ["bits_from_nodes", "nodes_from_bits", "popcount"]


def bits_from_nodes(nodes: List[int]) -> int:
    """Encode a node list into a bitset integer."""
    b = 0
    for v in nodes:
        b |= (1 << int(v))
    return b


def nodes_from_bits(bits: int) -> List[int]:
    """Decode a bitset integer into a sorted node list."""
    ids: List[int] = []
    x = bits
    while x:
        lb = x & -x
        ids.append(lb.bit_length() - 1)
        x ^= lb
    return ids


def popcount(x: int) -> int:
    """Count the number of set bits (1s) in a non-negative bitset integer."""
    try:
        return x.bit_count()
    except AttributeError:
        c = 0
        while x:
            x &= (x - 1)
            c += 1
        return c
