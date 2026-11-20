# -*- coding: utf-8 -*-
"""
A lenient, human-like field check for the absolute-score diagnostic.

The benchmark's Entity F1 demands the normalised strings be identical. A human
grader -- which is how Loem & Hosaka (2025) score zero-shot Qwen2-VL-2B on SROIE
at 0.94-0.95 -- accepts "2019-01-15" for "15/01/2019" and "RM 193.00" for
"193.00". This check approximates that judgement so the gap between our 0.34
and their 0.94 can be split into "the model misread" and "the metric is strict".
It is a diagnostic, never a benchmark metric.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.lenient_match import lenient_field_match, lenient_field_accuracy


class TestDate(unittest.TestCase):

    def test_same_date_in_another_format(self):
        for pred in ("2019-01-15", "15.01.2019", "15/1/2019", "15-01-19", "15 01 2019"):
            self.assertTrue(lenient_field_match("date", pred, "15/01/2019"), pred)

    def test_different_date(self):
        self.assertFalse(lenient_field_match("date", "16/01/2019", "15/01/2019"))
        self.assertFalse(lenient_field_match("date", "15/01/2018", "15/01/2019"))

    def test_time_after_the_date_is_ignored(self):
        self.assertTrue(lenient_field_match("date", "15/01/2019 10:32", "15/01/2019"))


class TestTotal(unittest.TestCase):

    def test_same_amount(self):
        for pred in ("RM 193.00", "193", "193.0", "RM193.00", "193,00"):
            self.assertTrue(lenient_field_match("total", pred, "193.00"), pred)

    def test_thousands_separator(self):
        self.assertTrue(lenient_field_match("total", "1,250.50", "1250.50"))

    def test_different_amount(self):
        self.assertFalse(lenient_field_match("total", "19.30", "193.00"))
        self.assertFalse(lenient_field_match("total", "", "193.00"))


class TestText(unittest.TestCase):

    def test_spacing_case_and_punctuation(self):
        self.assertTrue(lenient_field_match(
            "company", "OJC Marketing Sdn. Bhd.", "OJC MARKETING SDN BHD"))

    def test_one_misread_character_in_a_long_address(self):
        gt = "NO 2 & 4, JALAN BAYU 4, BANDAR SERI ALAM, 81750 MASAI, JOHOR"
        self.assertTrue(lenient_field_match("address", gt.replace("81750", "B1750"), gt))

    def test_a_different_company(self):
        self.assertFalse(lenient_field_match(
            "company", "GARDENIA BAKERIES (KL) SDN BHD", "OJC MARKETING SDN BHD"))

    def test_empty_prediction_is_wrong(self):
        self.assertFalse(lenient_field_match("company", "", "OJC MARKETING SDN BHD"))
        self.assertFalse(lenient_field_match("company", None, "OJC MARKETING SDN BHD"))


class TestAccuracy(unittest.TestCase):

    def test_share_of_fields_judged_correct(self):
        gt = {"company": "A SDN BHD", "date": "15/01/2019", "address": "X", "total": "1.00"}
        pred = {"company": "a sdn bhd", "date": "2019-01-15", "total": "9.00"}
        self.assertAlmostEqual(lenient_field_accuracy(pred, gt), 0.5)

    def test_not_a_dict_counts_as_nothing_read(self):
        gt = {"company": "A", "date": "1/1/2019", "address": "X", "total": "1"}
        self.assertEqual(lenient_field_accuracy(None, gt), 0.0)


if __name__ == "__main__":
    unittest.main()
