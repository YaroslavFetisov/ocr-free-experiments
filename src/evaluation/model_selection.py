# -*- coding: utf-8 -*-
"""
Which benchmark models run, and whether Qwen2-VL is loaded in 4-bit.

runners/run_prefiltered_benchmark.py reads MODELS_ONLY (comma-separated keys)
and LOAD_IN_4BIT ("0" for bf16) through this function. With neither set the
model list is returned unchanged, which is what runs 1-5 used.
"""
import inspect
from functools import partial


def _accepts_load_in_4bit(factory):
    target = factory.func if isinstance(factory, partial) else factory
    init = target.__init__ if inspect.isclass(target) else target
    return "load_in_4bit" in inspect.signature(init).parameters


def select_models(models, only=None, load_in_4bit=True):
    """models: [(key, factory)]. Returns the chosen entries in their original order."""
    chosen = list(models)
    if only:
        wanted = [k.strip() for k in only.split(",") if k.strip()]
        known = {k for k, _ in models}
        unknown = [k for k in wanted if k not in known]
        if unknown:
            raise ValueError("unknown model key(s) %s; known: %s" % (unknown, sorted(known)))
        chosen = [(k, f) for k, f in chosen if k in wanted]
    if not load_in_4bit:
        chosen = [(k, partial(f, load_in_4bit=False) if _accepts_load_in_4bit(f) else f)
                  for k, f in chosen]
    return chosen
