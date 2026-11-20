# -*- coding: utf-8 -*-
"""
Lenient, human-like judgement of one extracted field. Diagnostic only.

Used by runners/diagnose_absolute_scores.py to separate "the model misread the
receipt" from "the benchmark metric is strict". It approximates how a person
grades an answer, the way Loem & Hosaka (2025) scored zero-shot Qwen2-VL-2B on
SROIE; it is not their protocol and is never reported as a benchmark metric.

  date     same day, month and year, whatever the format
  total    same amount, currency and separators ignored
  text     letters and digits only, similarity >= TEXT_SIMILARITY
"""
import re

import rapidfuzz.distance.Levenshtein as Levenshtein   # same backend as metrics.py

TEXT_SIMILARITY = 0.8
FIELDS = ("company", "date", "address", "total")


def _date_parts(value):
    """Day, month, year as integers, year on four digits; None if not a date."""
    head = re.split(r"\s+\d{1,2}:\d{2}", str(value).strip())[0]
    groups = [int(g) for g in re.findall(r"\d+", head)]
    if len(groups) < 3:
        return None
    a, b, c = groups[:3]
    if a > 31:                       # year first: 2019-01-15
        year, month, day = a, b, c
    else:                            # day first: 15/01/2019
        day, month, year = a, b, c
    if year < 100:
        year += 2000
    return day, month, year


def _amount(value):
    text = re.sub(r"(?i)rm|myr|\$|\s", "", str(value))
    if re.fullmatch(r"\d+,\d{1,2}", text):
        text = text.replace(",", ".")
    text = text.replace(",", "")
    match = re.search(r"\d+(?:\.\d+)?", text)
    return float(match.group()) if match else None


def _letters_digits(value):
    return re.sub(r"[^0-9a-z]", "", str(value).lower())


def lenient_field_match(field, pred, gt):
    """Would a person accept `pred` as the value of `field` on this receipt?"""
    if pred is None or str(pred).strip() == "" or gt is None or str(gt).strip() == "":
        return False
    if field == "date":
        p, g = _date_parts(pred), _date_parts(gt)
        return p is not None and p == g
    if field == "total":
        p, g = _amount(pred), _amount(gt)
        return p is not None and g is not None and abs(p - g) < 0.005
    p, g = _letters_digits(pred), _letters_digits(gt)
    if not p or not g:
        return False
    return 1.0 - Levenshtein.distance(p, g) / max(len(p), len(g)) >= TEXT_SIMILARITY


def lenient_field_accuracy(pred_json, gt_json, fields=FIELDS):
    """Share of the ground-truth fields a person would accept."""
    if not isinstance(pred_json, dict):
        pred_json = {}
    keys = [f for f in fields if f in gt_json]
    if not keys:
        return 0.0
    return sum(lenient_field_match(f, pred_json.get(f), gt_json[f]) for f in keys) / len(keys)
