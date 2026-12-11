"""Merge consecutive execution-plan steps into larger SDK-compiled Runnables.

A FuryNo5 plan launches one EDF per step. Compiling consecutive steps' TCL sources
as one Runnable removes per-launch host and device overhead, but the SDK rejects
some kernel combinations. ``maxmerge`` finds those combinations, records them as
reusable rules and keeps every group as large as the SDK accepts. ``sidecar``
writes the result next to the package for fxbX to replay.
"""
