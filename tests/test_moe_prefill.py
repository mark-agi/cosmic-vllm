"""The optional prefill experiment may change only one launch flag."""
from unittest.mock import Mock, patch

import pytest

from cosmicvllm.engines import adapters


def plan(*, option=None, supports=True, edition="linux", count=1, mode="max_speed", **overrides):
    cfg = Mock()
    cfg.resolved_binaries.return_value = {"freetoken": "/venv/bin/ft"}
    cfg.speculative_enabled = False
    gpu = {"name": "NVIDIA GeForce RTX 4070", "vram_total_mib": 12282, "vram_free_mib": 11713}
    model = dict(path="/mock/test.gguf", name="test", format="gguf", max_context=262144,
                 architecture="qwen35moe", is_moe=True, expert_count=256,
                 host_cards=[dict(gpu, index=i) for i in range(count)])
    model.update(overrides)
    opt = {} if option is None else {"moe_prefill_hit_d2d": option}
    with patch.object(adapters, "_launch_engine", return_value=("cosmic_turbo", "")), \
         patch.object(adapters, "resolve_edition", return_value=edition), \
         patch.object(adapters, "supports_parallel_switch", return_value=supports) as probe:
        spec = adapters.resolve_launch_spec(model=model, cfg=cfg, port=50290, context_length=4096,
                                            engine_config=opt, mode=mode)
    return spec, probe


def test_explicit_prefill_flag_only():
    base, _ = plan()
    trial, probe = plan(option=True)
    assert trial.command == base.command + ["--moe-prefill-hit-d2d"]
    assert trial.resolved_options["moe_prefill_hit_d2d_requested"] is True
    probe.assert_called_once_with(["/venv/bin/ft", "serve"], "--moe-prefill-hit-d2d")


@pytest.mark.parametrize("arg", [None, False, 1, "yes", "true", "--other"])
def test_non_boolean_does_not_change_command(arg):
    spec, probe = plan(option=arg)
    assert "--moe-prefill-hit-d2d" not in spec.command
    assert "moe_prefill_hit_d2d_requested" not in spec.resolved_options
    probe.assert_not_called()


@pytest.mark.parametrize("kw", [dict(edition="windows"), dict(count=2), dict(mode="memory_tier"),
                                dict(is_moe=False), dict(is_moe=None), dict(architecture="qwen3moe"),
                                dict(host_cards=[dict(name="Tesla V100-PCIE-32GB", index=0)]),
                                dict(format="safetensors"), dict(supports=False)])
def test_no_unsupported_flag(kw):
    trial, _ = plan(option=True, **kw)
    assert "--moe-prefill-hit-d2d" not in trial.command
    assert not trial.resolved_options.get("moe_prefill_hit_d2d_requested")
