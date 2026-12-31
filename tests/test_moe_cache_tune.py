import runpy
import tempfile
import unittest
from pathlib import Path


tuner = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts' / 'moe-cache-tune.py'))
plan = tuner['placement_plan']
MIB = 1 << 20


class TestPlacementSweep(unittest.TestCase):
    def test_move_routed_blocks_not_dense_or_draft(self):
        sizes = {
            'blk.10.ffn_down_exps.weight': 2 * MIB,
            'blk.2.ffn_up_exps.weight': MIB,
            'blk.3.ffn_down.weight': 8 * MIB,
            'blk.6.ffn_gate_up_exps.weight': 3 * MIB,
            'blk.6.ffn_down_exps.weight': MIB,
            'blk.6.ffn_down_shexp.weight': MIB,
            'blk.6.ffn_gate_up_exps.bias': MIB,
            'blk.11.ffn_down_exps.weight': 8 * MIB,
            'blk.11.nextn.eh_proj.weight': MIB,
        }
        rows = plan(sizes, 3, 32, 2)
        self.assertEqual([(r['cutoff'], r['gpu_layers'], r['host_bytes'] // MIB, r['cache_mib']) for r in rows],
                         [(3, 2, 1, 32), (7, 1, 5, 36), (11, 0, 7, 38)])
        with self.assertRaisesRegex(SystemExit, 'only 2'):
            plan(sizes, 3, 32, 3)

    def test_partial_mib_carries_between_layers_without_overspending(self):
        sizes = {'blk.0.ffn_gate_chexps.weight': MIB,
                 'blk.1.ffn_down_exps.weight': 3 * MIB // 4,
                 'blk.2.ffn_up_exps.weight': MIB // 2}
        self.assertEqual([r['cache_mib'] for r in plan(sizes, 1, 8, 2)], [8, 8, 9])

    def test_no_host_experts(self):
        with self.assertRaisesRegex(SystemExit, 'at least one routed layer'):
            plan({'blk.4.ffn_down_exps.weight': MIB}, 4, 8, 1)

    def test_change_models_without_removing_sweep_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            tuner['prepare_calibration'](tmp, ['server', '-m', 'a.gguf'])
            (out / 'sweep-1').mkdir()
            score = out / 'sweep-1' / 'result.json'
            score.write_text('measured')
            profile = out / 'heat.bin'
            profile.write_bytes(b'heat')
            stale = out / 'run-512-0.95.trace'
            stale.touch()
            tuner['prepare_calibration'](tmp, ['server', '-m', 'b.gguf'])
            self.assertFalse(stale.exists())
            self.assertEqual(score.read_text(), 'measured')
            self.assertEqual(profile.read_bytes(), b'heat')


if __name__ == '__main__':
    unittest.main()
