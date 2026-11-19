# -*- coding: utf-8 -*-
"""
File I/O that survives a power cut in the middle of a benchmark.

Predictions are appended one JSON object per line and fsynced (see
runners/run_prefiltered_benchmark.py), so the only thing a power cut can damage
is the line being written at that instant: it ends up cut short, or replaced by
NUL bytes, and never gets its newline. `load_partial_predictions` drops exactly
that unfinished tail and cuts it from disk, so the run resumes by itself.

Anything else that fails to parse is not a power cut -- complete lines follow
it -- and is raised, never skipped.

`atomic_json_dump` writes the report to a temporary file and swaps it in with
os.replace, so a cut leaves either the old report or the new one, never half.
"""
import json
import os
import sys
import tempfile


def load_partial_predictions(path):
    """Records already on disk, keyed by "id". Repairs an unfinished last line."""
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        raw = f.read()

    complete_len = raw.rfind(b"\n") + 1      # 0 when there is no newline at all
    tail = raw[complete_len:]
    if tail:
        print("[RESUME] %s: dropping an unfinished last record (%d bytes), "
              "left by an interrupted write" % (path, len(tail)),
              file=sys.stderr, flush=True)
        with open(path, "r+b") as f:
            f.truncate(complete_len)
            f.flush()
            os.fsync(f.fileno())

    done = {}
    for line in raw[:complete_len].decode("utf-8").splitlines():
        if line.strip():
            record = json.loads(line)        # a broken complete line raises
            done[record["id"]] = record
    return done


def atomic_json_dump(obj, path):
    """json.dump that cannot leave a half-written file at `path`."""
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        os.remove(tmp)
        raise
