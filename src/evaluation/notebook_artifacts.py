# -*- coding: utf-8 -*-
"""
Load what is already computed; train or benchmark only what is not.

Used by the notebooks so that Run All is safe. Checkpoints are outside git, so a
cell that trains unconditionally would destroy the weights behind every reported
result. A folder that is neither empty nor a finished checkpoint is refused rather
than trained over: it may be the only copy of something worth inspecting.
"""
import json
import os

MIN_ADAPTER_BYTES = 1_000_000
MIN_HEAD_BYTES = 100_000
TRAINING_RECORDS = ("training_info.json", "stage3_training_info.json",
                    "full_method_training_info.json")


def _size(path):
    return os.path.getsize(path) if os.path.isfile(path) else 0


def read_training_record(output_dir):
    """The checkpoint's training record, or None if it has none."""
    for name in TRAINING_RECORDS:
        path = os.path.join(output_dir, name)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    return None


def checkpoint_state(output_dir, needs_head=False):
    """'missing', 'complete' or 'incomplete', judged from the physical files."""
    if not os.path.isdir(output_dir) or not os.listdir(output_dir):
        return "missing"
    if _size(os.path.join(output_dir, "adapter_model.safetensors")) <= MIN_ADAPTER_BYTES:
        return "incomplete"
    if needs_head and _size(os.path.join(output_dir, "bbox_head.pt")) <= MIN_HEAD_BYTES:
        return "incomplete"
    record = read_training_record(output_dir)
    if record is None or not str(record.get("status", "")).startswith("SUCCESS"):
        return "incomplete"
    return "complete"


def load_or_train(output_dir, train, needs_head=False, force=False, has_gpu=None):
    """Return the training record, calling train() only if the weights are absent."""
    state = checkpoint_state(output_dir, needs_head)
    if state == "complete" and not force:
        record = read_training_record(output_dir)
        print("[LOADED] %s (best epoch %s, %s)" % (output_dir, record.get("best_epoch"),
                                                   record.get("status")))
        return record
    if state == "incomplete" and not force:
        raise RuntimeError(
            "%s exists but is not a finished checkpoint. Inspect it, then remove it "
            "or set FORCE_RETRAIN = True." % output_dir)
    if has_gpu is None:
        import torch
        has_gpu = torch.cuda.is_available()
    if not has_gpu:
        raise RuntimeError("Training %s needs a CUDA GPU." % output_dir)

    print("[TRAINING] %s" % output_dir)
    train()
    if checkpoint_state(output_dir, needs_head) != "complete":
        raise RuntimeError("Training finished without a valid checkpoint in %s" % output_dir)
    return read_training_record(output_dir)


def report_is_complete(path, models, n_samples):
    """True if the benchmark report scored every model on all n_samples images."""
    if not os.path.isfile(path):
        return False
    with open(path, encoding="utf-8") as f:
        report = json.load(f)
    return all(m in report and report[m].get("total_evaluated_samples") == n_samples
               for m in models)


def load_or_run_report(path, models, n_samples, run):
    """Return (report, whether the runner had to be launched)."""
    ran = not report_is_complete(path, models, n_samples)
    if ran:
        run()
        if not report_is_complete(path, models, n_samples):
            raise RuntimeError("The benchmark finished but %s is still incomplete" % path)
    else:
        print("[LOADED] %s (%d models, %d images each)" % (path, len(models), n_samples))
    with open(path, encoding="utf-8") as f:
        return json.load(f), ran


def load_or_run_json(path, run, force=False):
    """Load a derived JSON file, recomputing it if absent or if force is set."""
    if force or not os.path.isfile(path):
        run()
        if not os.path.isfile(path):
            raise RuntimeError("The runner finished without writing %s" % path)
    else:
        print("[LOADED] %s" % path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summary_rows(report, models):
    """One row per model, with values read from the report."""
    rows = []
    for key in models:
        summary = report[key]["overall_summary"]
        rows.append({"model": key, "n": report[key]["total_evaluated_samples"],
                     "macro_f1": summary["macro_entity_f1"],
                     "macro_anls": summary["macro_anls"]})
    return rows


def find_test(stats, *fragments):
    """The single statistics entry whose key contains every fragment."""
    keys = [k for k in stats if all(fragment in k for fragment in fragments)]
    if len(keys) != 1:
        raise KeyError("%r match %d statistics entries: %s" % (fragments, len(keys), keys))
    return stats[keys[0]]
