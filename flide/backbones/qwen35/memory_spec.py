"""Qwen3.5 cache dimensions and peak scratch usage per layer."""
from ..pack import PACKED_INPUT_BYTES
from ...runtime.memory.spec import AttentionSpec, MemorySpec, RecurrentSpec
from ...runtime.memory.workspace import layer_bytes


def layer_layout(bb):
    item = bb.dtype.itemsize
    widths = set()
    for i, layer in enumerate(bb.layers):
        kv = 0
        if bb.layer_types[i] == "linear_attention":
            m = layer.linear_attn
            # Input projection, convolution QKV, gates, triangular solve and output.
            width = 4 * m.key_dim + 5 * m.value_dim + 67 * m.num_v_heads
            state = m.num_v_heads * m.head_k_dim * m.head_v_dim * 4
            row = width * item + m.num_v_heads * 4
        else:
            nh, nkv = bb._w[i]["heads"]
            state = 0
            kv = 2 * nkv * layer.self_attn.head_dim * item
            row = (5 * nh + 3 * nkv) * layer.self_attn.head_dim * item
        ffn = 3 * bb._w[i].get("inter", 0) * item
        widths.update(((row, state, kv), (ffn, 0, 0)))
    return tuple(widths)


def workspace_size(bb, tokens):
    """Standalone scratch for backbones outside the hybrid block pool."""
    return layer_bytes(layer_layout(bb), tokens, 1)


def memory_spec(bb, mark_dtype="fp32"):
    from .gdn_io import GatedDeltaIO

    kv, recurrent = [], []
    for i, layer in enumerate(bb.layers):
        if bb.layer_types[i] == "linear_attention":
            m = layer.linear_attn
            if m.conv1d.weight.shape[-1] != 4:
                raise ValueError("GDN checkpoint kernels require four-tap convolution")
            recurrent.append(RecurrentSpec(i, (m.num_v_heads, m.head_k_dim, m.head_v_dim),
                                           (4, 2 * m.key_dim + m.value_dim)))
        else:
            kv.append(AttentionSpec(i, (bb._w[i]["heads"][1], layer.self_attn.head_dim)))
    # Packed columns stay live across every layer. Tree batches use a
    # subset of this reservation for their input IDs and positions.
    layout = tuple((row + PACKED_INPUT_BYTES, state, ctx) for row, state, ctx in layer_layout(bb))
    return MemorySpec(bb.dtype, tuple(kv), tuple(recurrent), layout,
                      getattr(bb, "state_slots", None), mark_dtype, GatedDeltaIO, packed_inputs=True)
