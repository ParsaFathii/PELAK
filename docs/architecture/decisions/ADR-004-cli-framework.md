# ADR-004 — CLI framework

**Status:** accepted (2026-10-04)

## Context
The CLI must expose 8+ commands with rich help, typed options and
human-readable errors.

## Decision
Typer (type-hint driven, built on click) with rich console output and
table-formatted results. Errors print message + hint and exit non-zero;
`--verbose` shows tracebacks for developers.

## Consequences
+ Declarative, typed, excellent help UX.
− Typer is a core dependency — justified by it being tiny and pure-Python.
