# -*- coding: utf-8 -*-
"""
Notebooks load what is already computed and only train or benchmark what is not.

Checkpoints are not in git. A notebook cell that trains unconditionally destroys
the weights every reported result rests on the moment someone presses Run All.
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.notebook_artifacts import (
    MIN_ADAPTER_BYTES,
    MIN_HEAD_BYTES,
    checkpoint_state,
    find_test,
    load_or_run_json,
    load_or_run_report,
    load_or_train,
    report_is_complete,
    summary_rows,
)


def write_bytes(path, size):
    with open(path, "wb") as f:
        f.write(b"\0" * size)


def make_checkpoint(path, head=False, status="SUCCESS_BASELINE_COMPLETED",
                    info="training_info.json", adapter=MIN_ADAPTER_BYTES + 1):
    os.makedirs(path, exist_ok=True)
    write_bytes(os.path.join(path, "adapter_model.safetensors"), adapter)
    if head:
        write_bytes(os.path.join(path, "bbox_head.pt"), MIN_HEAD_BYTES + 1)
    with open(os.path.join(path, info), "w", encoding="utf-8") as f:
        json.dump({"status": status, "best_epoch": 6}, f)


def entry(n, f1=0.5, anls=0.7):
    return {"total_evaluated_samples": n,
            "overall_summary": {"macro_entity_f1": f1, "macro_anls": anls}}


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = os.path.join(self._tmp.name, "ckpt")
        self.calls = 0

    def path(self, name):
        return os.path.join(self._tmp.name, name)

    def count(self):
        self.calls += 1


class TestCheckpointState(Base):

    def test_absent_or_empty_folder_is_missing(self):
        self.assertEqual(checkpoint_state(self.dir), "missing")
        os.makedirs(self.dir)
        self.assertEqual(checkpoint_state(self.dir), "missing")

    def test_all_record_names_are_recognised(self):
        for info in ("training_info.json", "stage3_training_info.json",
                     "full_method_training_info.json"):
            path = self.path(info + "_dir")
            make_checkpoint(path, info=info)
            self.assertEqual(checkpoint_state(path), "complete", info)

    def test_tiny_weights_are_not_a_checkpoint(self):
        make_checkpoint(self.dir, adapter=100)
        self.assertEqual(checkpoint_state(self.dir), "incomplete")

    def test_dry_run_record_is_not_a_checkpoint(self):
        make_checkpoint(self.dir, status="DRY_RUN_NO_TRAINING_PERFORMED")
        self.assertEqual(checkpoint_state(self.dir), "incomplete")

    def test_method_without_head_is_incomplete(self):
        make_checkpoint(self.dir)
        self.assertEqual(checkpoint_state(self.dir, needs_head=True), "incomplete")

    def test_method_with_head_is_complete(self):
        make_checkpoint(self.dir, head=True)
        self.assertEqual(checkpoint_state(self.dir, needs_head=True), "complete")


class TestLoadOrTrain(Base):

    def test_complete_checkpoint_is_loaded_and_never_trained(self):
        make_checkpoint(self.dir)
        record = load_or_train(self.dir, self.count, has_gpu=True)
        self.assertEqual(self.calls, 0)
        self.assertEqual(record["best_epoch"], 6)

    def test_missing_checkpoint_is_trained(self):
        def train():
            self.count()
            make_checkpoint(self.dir)
        record = load_or_train(self.dir, train, has_gpu=True)
        self.assertEqual(self.calls, 1)
        self.assertEqual(record["status"], "SUCCESS_BASELINE_COMPLETED")

    def test_incomplete_checkpoint_is_refused_not_overwritten(self):
        make_checkpoint(self.dir, adapter=100)
        with self.assertRaises(RuntimeError):
            load_or_train(self.dir, self.count, has_gpu=True)
        self.assertEqual(self.calls, 0)

    def test_force_retrains_a_complete_checkpoint(self):
        make_checkpoint(self.dir)
        load_or_train(self.dir, self.count, force=True, has_gpu=True)
        self.assertEqual(self.calls, 1)

    def test_training_without_a_gpu_fails_instead_of_dry_running(self):
        with self.assertRaises(RuntimeError):
            load_or_train(self.dir, self.count, has_gpu=False)
        self.assertEqual(self.calls, 0)

    def test_complete_checkpoint_loads_without_a_gpu(self):
        make_checkpoint(self.dir)
        load_or_train(self.dir, self.count, has_gpu=False)
        self.assertEqual(self.calls, 0)

    def test_training_that_leaves_no_valid_checkpoint_fails(self):
        with self.assertRaises(RuntimeError):
            load_or_train(self.dir, self.count, has_gpu=True)


class TestReports(Base):

    def write(self, name, payload):
        path = self.path(name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return path

    def test_report_completeness(self):
        path = self.write("r.json", {"a": entry(10), "b": entry(9)})
        self.assertTrue(report_is_complete(path, ["a"], 10))
        self.assertFalse(report_is_complete(path, ["a", "b"], 10))   # short model
        self.assertFalse(report_is_complete(path, ["a", "c"], 10))   # absent model
        self.assertFalse(report_is_complete(self.path("none.json"), ["a"], 10))

    def test_complete_report_is_loaded_without_running(self):
        path = self.write("r.json", {"a": entry(10)})
        report, ran = load_or_run_report(path, ["a"], 10, self.count)
        self.assertFalse(ran)
        self.assertEqual(self.calls, 0)
        self.assertIn("a", report)

    def test_partial_report_is_completed_by_the_runner(self):
        path = self.write("r.json", {"a": entry(5)})

        def run():
            self.count()
            self.write("r.json", {"a": entry(10)})
        _, ran = load_or_run_report(path, ["a"], 10, run)
        self.assertTrue(ran)
        self.assertEqual(self.calls, 1)

    def test_runner_that_leaves_a_partial_report_fails(self):
        path = self.write("r.json", {"a": entry(5)})
        with self.assertRaises(RuntimeError):
            load_or_run_report(path, ["a"], 10, self.count)

    def test_json_is_loaded_without_running(self):
        path = self.write("s.json", {"x": 1})
        self.assertEqual(load_or_run_json(path, self.count), {"x": 1})
        self.assertEqual(self.calls, 0)

    def test_json_is_recomputed_when_its_report_changed(self):
        path = self.write("s.json", {"x": 1})

        def run():
            self.count()
            self.write("s.json", {"x": 2})
        self.assertEqual(load_or_run_json(path, run, force=True), {"x": 2})
        self.assertEqual(self.calls, 1)

    def test_runner_that_writes_no_json_fails(self):
        with self.assertRaises(RuntimeError):
            load_or_run_json(self.path("none.json"), self.count)

    def test_summary_rows_come_from_the_report(self):
        rows = summary_rows({"b": entry(10, 0.2, 0.3), "a": entry(10, 0.4, 0.6)}, ["a", "b"])
        self.assertEqual([r["model"] for r in rows], ["a", "b"])
        self.assertEqual(rows[0]["macro_f1"], 0.4)
        self.assertEqual(rows[1]["macro_anls"], 0.3)
        self.assertEqual(rows[0]["n"], 10)

    def test_find_test_matches_exactly_one_key(self):
        stats = {"H1: X vs Y": {"p": 1}, "H1: X vs Y [ANLS]": {"p": 2}, "Z vs Y [ANLS]": {"p": 3}}
        self.assertEqual(find_test(stats, "X vs Y", "[ANLS]")["p"], 2)
        with self.assertRaises(KeyError):
            find_test(stats, "vs Y", "[ANLS]")      # ambiguous
        with self.assertRaises(KeyError):
            find_test(stats, "nothing")


if __name__ == "__main__":
    unittest.main()
