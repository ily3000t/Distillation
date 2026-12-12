import unittest

from scripts.report_exit import contrast, movement_summary, verify_episodes, verify_probes
from scripts.report_weaving import START_FIELDS


class ExitReportTest(unittest.TestCase):
    def test_include_unchanged_and_reversals(self):
        w, l = dict(outcome="success"), dict(outcome="timeout")
        result = contrast([(w, w), (w, l), (l, w), (l, l), (l, w)])
        self.assertEqual((result["n"], result["gains"], result["losses"], result["delta_pp"]), (5, 2, 1, 20))
        self.assertIsNone(contrast([])["delta_pp"])

    def test_starts_must_match_even_if_all_episodes_were_logged(self):
        cfg = dict(profile="extreme", tasks=["B"], seeds=[1], labels=["a", "b"])
        a = dict.fromkeys(START_FIELDS, 1)
        a.update(profile="extreme", task="B", policy="a", seed=1, outcome="success",
                 seconds=.5, entered_at=.5, start_hash="h",
                 trace=[dict(hash="h", dt=.5, t=0, phase="before")])
        b = dict(a, policy="b")
        self.assertEqual(len(verify_episodes(cfg, [a, b])[0]), 2)
        for wrong in ([a], [a, a], [a, dict(b, start_s=9)]):
            with self.assertRaises(ValueError):
                verify_episodes(cfg, wrong)

    def test_no_disagreement_means_no_intervention(self):
        spec = dict(probe_task="B", drivers=["sd10"], references=["teacher"],
                    phases=["before"], durations=["once"])
        base = dict(outcome="timeout", seconds=45, changes=0)
        eps = {("sd10-11", "B", 1): dict(base, trace=[dict(teacher=dict(different=False))])}
        b = dict(base, task="B", policy="sd10-11", seed=1, reference="teacher",
                 phase="before", duration="once", trigger=None, steps=0)
        self.assertEqual(len(verify_probes(spec, eps, [b])), 1)
        for wrong in ([], [b, b], [dict(b, trigger=0)], [dict(b, outcome="success")]):
            with self.assertRaises(ValueError):
                verify_probes(spec, eps, wrong)

    def test_post_time_excludes_pre_entry_and_never_entered(self):
        pre = dict(phase="before", t=0., dt=.5, opening=False, action=6,
                   invalid=False, queue=True, slow=True)
        post = dict(pre, phase="after", t=.5, dt=.2)
        a = dict(task="B", trace=[pre, post], outcome="timeout", entered_at=.5, entered_remaining=100)
        b = dict(a, trace=[pre], entered_at=None, entered_remaining=None)
        row = movement_summary([a, b])
        self.assertEqual((row["post_queue_s"], row["post_s"], row["pre_queue_s"]), (.2, .2, .5))
        self.assertEqual((row["timeout_after"], row["entry_before_opening"]), (1, 1))
        self.assertEqual(row["first_request_s"], 0)
        self.assertIsNone(row["first_gap_s"])
