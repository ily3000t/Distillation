import unittest

from scripts.evaluate_distill import check_budget
from weaving.distillation import distill_config


class EvaluationTest(unittest.TestCase):
    def test_equal_query_count_is_distinct_from_label_reads(self):
        cfg = distill_config()
        row = dict(policy_queries=65536, steps=65536, optimizer_steps=10240,
                   teacher_unchanged=True, target_reads=655360, teacher_sha256="frozen")
        check_budget(row, cfg, "ppd", "frozen")
        check_budget(row, cfg, "td10", "frozen")
        with self.assertRaises(ValueError):
            check_budget(row, cfg, "td", "frozen")
        for field, bad in (("teacher_unchanged", False), ("policy_queries", 655360),
                           ("target_reads", 65536), ("teacher_sha256", "other")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_budget({**row, field: bad}, cfg, "ppd", "frozen")
