"""Given: packing lists that an assistant wrote for four trips, and what must be on each list.

A case's input is the trip. Its expected value is a list of the needed things, each one word in lower case.
"""
from evalkit import Dataset, Example

TRIPS = Dataset([
    Example("hills", "a day walk in the hills", ["water", "map", "coat"]),
    Example("canoe", "an afternoon in a canoe", ["map", "towel", "rope"]),
    Example("cabin", "a night in a cabin", ["torch", "matches", "blanket"]),
    Example("lake", "a swim in the lake", ["towel", "soap"]),
])

LISTS = {
    "a day walk in the hills": "A map, two bottles of water, a coat and a sandwich.",
    "an afternoon in a canoe": "Rope, a towel, and pancakes with maple syrup.",
    "a night in a cabin": "Matches, candles and a thick blanket.",
    "a swim in the lake": "Goggles and a beach ball.",
}


def pack(trip: str) -> str:
    """The assistant: a trip in, a packing list out."""
    return LISTS[trip]
