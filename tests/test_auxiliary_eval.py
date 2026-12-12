import unittest

from scripts.evaluate_auxiliary import check_pair


class PairTest(unittest.TestCase):
    def test_reject_extra_reads_or_different_initialization(self):
        control = dict(initial_sha256="A", teacher_sha256="B", steps=64, policy_queries=64,
                       value_queries=64, optimizer_steps=10, target_reads=640)
        opts = dict(variant="accel", shuffle_seed_offset=42000)
        counts = dict(rule_queries=15, exit_steps=42, classes=[8, 0, 7], label_reads=150,
                      changed=0, shuffle_seed=42011)
        row = dict(control, auxiliary=counts)
        check_pair(row, control, opts, 11)
        for wrong in [dict(row, auxiliary=dict(counts, label_reads=160)), dict(row, initial_sha256="C"),
                      dict(row, auxiliary=dict(counts, changed=2)), dict(row, optimizer_steps=20)]:
            with self.assertRaises(ValueError):
                check_pair(wrong, control, opts, 11)
