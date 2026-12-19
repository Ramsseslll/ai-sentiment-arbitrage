"""Safety checks for the GUI entrypoint. Does not import heavy trading libraries."""
import ast
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
class ResearchOnlyUITests(unittest.TestCase):
    def test_gui_does_not_run_broker_mode(self):
        src=(ROOT/'safe_backtest.py').read_text(encoding='utf-8')
        tree=ast.parse(src)
        called=[n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute) and isinstance(n.ctx,ast.Load)]
        self.assertIn('run_backtest',called)
        self.assertNotIn('run_paper_or_live',called)
        self.assertNotIn('submit_order',called)
    def test_config_uses_explicit_safe_wrapper(self):
        import json
        config=json.loads((ROOT/'gui_config.json').read_text(encoding='utf-8'))
        self.assertEqual(config['commands'],[['{python}','safe_backtest.py']])
        self.assertEqual(config.get('env',{}).get('TRADING_MODE'),'backtest')
if __name__=='__main__':unittest.main()
