"""CLI capability and opt-in boundaries for the 4K single-user profile."""
import unittest
from unittest.mock import patch,Mock
from contextlib import ExitStack
from cosmicvllm.engines import adapters as api

class SingleUserTests(unittest.TestCase):
    def plan(self, *, switch=True, context=4096, old=False, cards=1, platform='linux', **model_changes):
        cfg=Mock()
        cfg.resolved_binaries.return_value={'freetoken':'/venv/bin/ft'}
        cfg.speculative_enabled=False
        gpu={'name':'NVIDIA GeForce RTX 4070','vram_total_mib':12282,'vram_free_mib':11713,'index':1}
        model={'path':'/models/dense.gguf','name':'dense','format':'gguf','host_cards':[dict(gpu,index=i) for i in range(cards)],'is_moe':False,'max_context':32768,**model_changes}
        with ExitStack() as scopes:
            scopes.enter_context(patch.object(api,'_launch_engine',return_value=('cosmic_turbo','')))
            scopes.enter_context(patch.object(api,'resolve_edition',return_value=platform))
            scopes.enter_context(patch.object(api,'supports_parallel_switch',side_effect=lambda cmd,flag: not old or flag!='--num-tokens'))
            return api.resolve_launch_spec(model=model,cfg=cfg,port=49152,context_length=context,
                    engine_config={} if switch is None else {'single_user':switch})
    def test_caps(self):
        plan=self.plan()
        self.assertTrue(plan.resolved_options['single_user'])
        for flag,value in (('--max-seq-len-override','4096'),('--cuda-graph-max-bs','1'),('--max-running-requests','1'),('--memory-ratio','0.75'),('--num-tokens','8192')):
            self.assertEqual(plan.command[plan.command.index(flag)+1],value)
    def test_unchanged(self):
        for case in ({'old':True},{'switch':None},{'switch':'true'},{'switch':False},{'context':8192},{'is_moe':True},{'is_moe':None},{'cards':2},{'platform':'windows'},{'format':'safetensors'}):
            with self.subTest(**case):
                spec=self.plan(**case)
                self.assertNotIn('single_user',spec.resolved_options)
                for flag in ('--max-running-requests','--max-seq-len-override','--cuda-graph-max-bs','--memory-ratio','--num-tokens'):
                    self.assertNotIn(flag,spec.command)

if __name__=='__main__':unittest.main(verbosity=2)
