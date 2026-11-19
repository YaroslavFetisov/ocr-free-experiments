# -*- coding: utf-8 -*-
"""
Resuming a benchmark after the power goes out.

The runner appends one prediction per line and fsyncs it, so a power cut can
cost at most the line being written at that moment. Two things used to turn
that into a crash on restart:

  * the half-written last line made json.loads raise, so the run could never
    continue without someone editing the file by hand;
  * the report was rewritten in place, so a cut during the write left a file
    that json.load cannot read.

A broken line in the MIDDLE of a file is not a power cut -- later lines were
written after it -- and must still fail loudly (AGENTS.md, rule 2).
"""
import json
import os
import tempfile
import unittest

from src.evaluation.resume_io import atomic_json_dump, load_partial_predictions


def _write(path, data):
    with open(path, "wb") as f:
        f.write(data)


class TestLoadPartialPredictions(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "model.jsonl")

    def _line(self, i):
        return (json.dumps({"id": "doc%d" % i, "prediction": {}}) + "\n").encode("utf-8")

    def test_missing_file_means_nothing_done(self):
        self.assertEqual(load_partial_predictions(self.path), {})

    def test_complete_file_loads_every_record(self):
        _write(self.path, self._line(1) + self._line(2))
        self.assertEqual(sorted(load_partial_predictions(self.path)), ["doc1", "doc2"])

    def test_half_written_last_line_is_dropped_and_cut_from_disk(self):
        good = self._line(1) + self._line(2)
        _write(self.path, good + b'{"id": "doc3", "predic')
        done = load_partial_predictions(self.path)
        self.assertEqual(sorted(done), ["doc1", "doc2"])
        # Cut from the file too, or the next append would glue a new record
        # onto the fragment and break the line after it.
        with open(self.path, "rb") as f:
            self.assertEqual(f.read(), good)

    def test_zero_filled_tail_is_treated_as_unfinished(self):
        """NTFS can leave a run of NUL bytes where the unflushed write was."""
        good = self._line(1)
        _write(self.path, good + b"\x00" * 64)
        self.assertEqual(sorted(load_partial_predictions(self.path)), ["doc1"])
        with open(self.path, "rb") as f:
            self.assertEqual(f.read(), good)

    def test_appending_after_recovery_gives_a_valid_file(self):
        _write(self.path, self._line(1) + b'{"id": "do')
        load_partial_predictions(self.path)
        with open(self.path, "ab") as f:
            f.write(self._line(2))
        self.assertEqual(sorted(load_partial_predictions(self.path)), ["doc1", "doc2"])

    def test_broken_line_in_the_middle_still_fails(self):
        _write(self.path, self._line(1) + b"not json\n" + self._line(2))
        with self.assertRaises(json.JSONDecodeError):
            load_partial_predictions(self.path)


class TestAtomicJsonDump(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "report.json")

    def test_writes_readable_json(self):
        atomic_json_dump({"a": "кирилиця"}, self.path)
        with open(self.path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"a": "кирилиця"})

    def test_failed_write_leaves_the_previous_report_intact(self):
        atomic_json_dump({"model": 1}, self.path)
        with self.assertRaises(TypeError):
            atomic_json_dump({"model": object()}, self.path)   # not serialisable
        with open(self.path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"model": 1})

    def test_leaves_no_temporary_files_behind(self):
        atomic_json_dump({"a": 1}, self.path)
        with self.assertRaises(TypeError):
            atomic_json_dump({"a": object()}, self.path)
        self.assertEqual(os.listdir(self.dir), ["report.json"])


if __name__ == "__main__":
    unittest.main()
