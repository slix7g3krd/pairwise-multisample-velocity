import pytest
import av.sampler as mod

CASES = [
    ("smp_velocity_layer_barrier", (1,)),
    ("smp_voice_steal_fade", (1,)),
    ("smp_sample_clock", (1,)),
    ("smp_loop_phase", (1,)),
    ("smp_deterministic_round_robin", (1,)),
    ("smp_render_snapshot", (1,)),
    ("smp_sampler_graph", (1,)),
    ("load_sampler", (1,)),
    ("build_sampler", (1,)),
    ("render_sampler", (1,)),
    ("validate_sampler", (1,)),
    ("metrics_sampler", (1,)),
    ("audit_sampler", (1,)),
    ("fallback_sampler", (1,)),
    ("determinism_sampler", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
