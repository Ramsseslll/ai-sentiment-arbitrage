"""GUI integration checks; run: python -m unittest discover -s gui_tests -v"""
from __future__ import annotations
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gui_core import (checked_path, compile_commands, load_config, normalize_date, read_table, run_analysis)

class DashboardTests(unittest.TestCase):
    def test_config_accepted(self):
        cfg=load_config(ROOT/'gui_config.json')
        self.assertTrue(cfg['commands'])
        self.assertTrue(cfg['title'])
        self.assertEqual(len(compile_commands(cfg)),len(cfg['commands']))

    def test_relative_paths_only(self):
        with self.assertRaises(ValueError):
            checked_path(ROOT, '../outside.txt')

    def test_date_validation(self):
        self.assertEqual(normalize_date('2026-11-30'),'2026-11-30')
        with self.assertRaises(ValueError):
            normalize_date('30/11/2026')

    def test_runner_success_and_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/'engine.py').write_text('from pathlib import Path\nimport csv\np=Path("reports")\np.mkdir(exist_ok=True)\n(p/"sample.csv").write_text("item,value\\nA,2\\n")',encoding='utf-8')
            config=dict(commands=[['{python}','engine.py']],primary='reports/sample.csv',
                        images=[],files=['reports/sample.csv'],timeout=8)
            result=run_analysis(config,root=root)
            self.assertIn('completed', result[0])
            self.assertEqual(result[2]['data'][0],['A','2'])
            self.assertEqual(len(result[5]),1)
            (root/'engine.py').write_text('raise RuntimeError("purposeful error")',encoding='utf-8')
            failed=run_analysis(config,root=root)
            self.assertIn('failed',failed[0].lower())
            self.assertIsNone(failed[2])


    def test_bad_parameter_inputs_fail_before_execution(self):
        from gui_core import normalize_parameters
        cfg={"parameters":[{"name":"ticker","type":"ticker","default":"SPY"},
                           {"name":"start","type":"date","default":"2020-01-01"},
                           {"name":"end","type":"date","default":"2021-01-01"},
                           {"name":"horizon","type":"integer","default":10,"min":1,"max":50}]}
        self.assertEqual(normalize_parameters(cfg)["ticker"],"SPY")
        with self.assertRaises(ValueError):
            normalize_parameters(cfg,{"ticker":"X; rm -rf /"})
        with self.assertRaises(ValueError):
            normalize_parameters(cfg,{"start":"2025-01-01", "end":"2021-01-01"})
        with self.assertRaises(ValueError):
            normalize_parameters(cfg,{"horizon":500})

    def test_param_command_compiles_without_shell(self):
        cfg={"commands":[["{python}","example.py","--ticker","{param:ticker}"]],
             "parameters":[{"name":"ticker","type":"ticker","default":"SPY"}]}
        actual=compile_commands(cfg,params={"ticker":"QQQ"})
        self.assertEqual(actual[0][-2:],["--ticker","QQQ"])

if __name__=='__main__':unittest.main()
