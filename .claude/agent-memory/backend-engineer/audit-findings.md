# VLTK Backend Audit Findings (2026-02-06)

Complete findings organized by severity. Each finding includes file path and line numbers.

## CRITICAL

### C1 - poses.data.tolist() memory explosion
### C2 - Blocking synchronous I/O in async handlers
### C3 - Unbounded video discovery can OOM server

See main audit report for details.

## HIGH

### H1 - In-memory job/session storage without hard limits
### H2 - _user_dataset_cache has no max size
### H3 - nlf_deps imports torch at module level
### H4 - Error messages leak internal paths

## MEDIUM

### M1 - @app.on_event("startup") deprecated
### M2 - XML parsing without defusedxml
### M3 - FileExistsError shadowing builtin
### M4 - Feature detection N+1 pattern

## LOW

### L1 - Unused len() calls in features.py
### L2 - No request ID / correlation tracking
### L3 - Health endpoint logs on every call
