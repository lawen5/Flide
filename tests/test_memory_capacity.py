import pytest

from flide.runtime.memory.budget import WorkspaceCapacityError
from flide.runtime.memory.capacity import DeviceProfile, plan_capacity


def capacity(**changes):
    args = dict(available=128 * 8192, layout=((32, 2048, 0), (48, 0, 8)),
                block=8192, rows=16, layers=2, state_slots=512, tokens=1024,
                chunk=128, model_limit=4096, requested=None)
    return plan_capacity(**{**args, **changes})


def test_resident_weights_and_graphs_are_not_subtracted_twice():
    sample = DeviceProfile(free=8000, total=10000, transient_peak=500, graph_reserved=1500,
                           sample_tokens=1024)
    assert sample.available() == 7500
    assert sample.available(.1) == 6500
    assert sample.available(.9) == 0


@pytest.mark.parametrize("minimum", [None, 256])
def test_capacity_matches_last_cold_chunk_and_whole_blocks(minimum):
    plan = capacity(available=132 * 8192 - 1, minimum=minimum)
    assert plan.budget.planned_bytes == 131 * 8192
    # One layer needs ceil((130 * 32 + 2048 + 4096) / 8192) = 2 blocks.
    data = plan.budget.state_slots.capacity
    assert plan.max_prefix == (data - 2) * 16
    assert capacity(available=132 * 8192 - 1, minimum=minimum,
                    requested=plan.max_prefix + 1).max_prefix >= plan.max_prefix
    # Shrinking dedicated workspace can reclaim some blocks. Even with just
    # two scratch blocks, two state blocks and an 8 KiB accumulator leave 123 KV pages.
    with pytest.raises(WorkspaceCapacityError):
        capacity(minimum=minimum, requested=123 * 16 + 2, accumulator_bytes=8192)
    with pytest.raises(WorkspaceCapacityError):
        capacity(minimum=minimum, available=12 * 8192)


def test_one_layer_without_chunking_and_no_checkpoint_reservation():
    plan = capacity(chunk=0, available=10**9)
    assert plan.budget.state_slots.capacity == 0
    assert plan.budget.workspace_blocks.capacity == 7
    assert plan.budget.planned_bytes == 7 * 8192
    assert plan.max_levels == 25
    assert plan.max_prefix == 1108
    measured = capacity(chunk=0, available=10**9, workspace_peak=132 * 8192 + 1)
    assert measured.budget.workspace_blocks.capacity == 133
    assert measured.max_levels == 512 and measured.max_prefix == 4095
    assert capacity(chunk=0, available=8192).max_forward == 64
    with pytest.raises(WorkspaceCapacityError):
        capacity(chunk=0, available=8192, requested=65)


def test_cache_minimum_accumulator_and_model_limit():
    size = 2 * 8192 + 512
    plan = capacity(minimum=256, accumulator_bytes=size)
    assert plan.budget.accumulator_bytes == size
    assert plan.budget.planned_bytes == 125 * 8192 + size
    assert plan.max_prefix == (plan.budget.state_slots.capacity - 2) * 16
    assert capacity(chunk=0, accumulator_bytes=size).budget.accumulator_bytes == 0
    with pytest.raises(WorkspaceCapacityError, match="accumulator"):
        capacity(available=size - 1, accumulator_bytes=size)
    assert capacity(model_limit=512).max_prefix == 511
    with pytest.raises(WorkspaceCapacityError, match="history"):
        capacity(minimum=4096)


def test_model_context_applies_per_path_before_launch():
    from flide.runtime.engine import Engine, Plan, Read

    eng = Engine.__new__(Engine)
    eng._model_context = 64
    eng._check_context(Plan([2]*62, [[3, 4], [5, 6]], (Read(None),)))
    with pytest.raises(WorkspaceCapacityError, match="context limit 64"):
        eng._check_context(Plan([2]*62, [[3, 4], [5, 6, 7]], (Read(None),)))
