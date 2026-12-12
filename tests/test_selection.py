import unittest

from scripts.evaluate_weaving import rank


class SelectionTest(unittest.TestCase):
    def test_rank_prioritizes_validation_success(self):
        reference = dict(success=30, collision=0, mean_return=4, step=16384)
        for alt in (dict(step=32768), dict(collision=1, mean_return=10),
                    dict(success=29, mean_return=15), dict(mean_return=3)):
            self.assertGreater(rank(reference), rank({**reference, **alt}))
