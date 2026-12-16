"""Experimental timeline, training windows, and validation groups."""

import math

import numpy as np
import pandas as pd


def normalize_phases(rows, start, stop):
    """A phase starts at its onset and runs until the next onset."""
    phases = []
    for name, time in rows:
        name = name.strip()
        if not name and not str(time).strip():
            continue
        try:
            onset = float(time)
        except (ValueError, TypeError):
            raise ValueError(
                f"Enter an onset in seconds for {name or 'each phase'}."
            ) from None
        if not name or not start <= onset < stop:
            raise ValueError(
                f"Each phase needs a name and an onset from {start:.3f} to before {stop:.3f} s."
            )
        phases.append({"name": name, "onset": onset})
    phases.sort(key=lambda phase: phase["onset"])
    if len({phase["onset"] for phase in phases}) != len(phases):
        raise ValueError(
            "Use one phase per onset. Combine names for simultaneous changes."
        )
    return phases


def plan_clips(start, stop, phases, count, duration):
    """Spread clips within phases, adding one per phase when needed."""
    onsets = [p["onset"] for p in phases]
    names = [p["name"] for p in phases]
    if not onsets or onsets[0] > start:
        onsets.insert(0, start)
        names.insert(0, "Before first phase" if phases else "Recording")
    intervals = list(zip(onsets, onsets[1:] + [stop], names))
    capacities = [
        max(1, math.floor((end - begin) / duration)) for begin, end, _ in intervals
    ]
    allocation = [1] * len(intervals)
    while sum(allocation) < count:
        eligible = [i for i, cap in enumerate(capacities) if allocation[i] < cap]
        if not eligible:
            break
        index = min(eligible, key=lambda i: (allocation[i], -capacities[i]))
        allocation[index] += 1
    clips = []
    for (begin, end, name), number in zip(intervals, allocation):
        edges = np.linspace(begin, end, number + 1)
        for left, right in zip(edges, edges[1:]):
            width = min(duration, right - left)
            clip_start = float(max(left, (left + right - width) / 2))
            clips.append((clip_start, float(min(right, clip_start + width)), name))
    return clips


def clip_validation_groups(frame, block_seconds):
    """Return None for legacy labels, or keep intersecting clip bounds together."""
    if not {"clip_start", "clip_stop"}.issubset(frame.columns):
        return None
    times = frame["time_seconds"].to_numpy(dtype=float)
    starts = pd.to_numeric(frame["clip_start"], errors="coerce").to_numpy(dtype=float)
    stops = pd.to_numeric(frame["clip_stop"], errors="coerce").to_numpy(dtype=float)
    valid = (
        (starts <= times) & (times < stops) & np.isfinite(starts) & np.isfinite(stops)
    )
    if not valid.any():
        return None
    intervals = sorted(set(zip(starts[valid], stops[valid])))
    merged = []
    for start, stop in intervals:
        if merged and start < merged[-1][1]:
            merged[-1][1] = max(stop, merged[-1][1])
        else:
            merged.append([start, stop])
    blocks = np.floor((times - times.min()) / block_seconds).astype(int)
    groups = -1 - blocks
    for group, (start, stop) in enumerate(merged):
        groups[(times >= start) & (times < stop)] = group
    return groups
