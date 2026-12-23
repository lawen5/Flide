"""Compile the native expert kernels for SM120 even on CI without a Blackwell GPU."""
import pytest

triton = pytest.importorskip("triton")
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from flide.kernels import nvfp4


def compile_sm120(kernel, types, warps=4, **constants):
    runtime = iter(types.split())
    signature = {key: "constexpr" if key in constants else next(runtime) for key in kernel.arg_names}
    assert next(runtime, None) is None
    attrs = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(signature.values()) if ty.startswith("*")}
    src = ASTSource(kernel, signature, constexprs=constants, attrs=attrs)
    code = triton.compile(src, target=GPUTarget("cuda", 120, 32), options={"num_warps": warps, "num_stages": 3})
    assert code.asm["cubin"]
    assert code.metadata.shared <= 99 * 1024


def test_nvfp4_producers():
    types = "*bf16 *fp32 *u8 *fp8e4nv i32"
    compile_sm120(nvfp4._quantize, types, BG=32)
    compile_sm120(nvfp4._swiglu_quantize, types + " i32", N=512, BG=128)


@pytest.mark.parametrize("pairs", [8, 16384])
def test_nvfp4_expert_tiles(pairs):
    gate, down = nvfp4.expert_tiles(pairs)
    operands = "*u8 *fp8e4nv *u8 *fp8e4nv *fp32 *fp32 "
    routing = " *i32 *i32 *i32 i32"
    bm = gate[0]
    compile_sm120(nvfp4._gate_up_swiglu_quantize, operands + "*fp32 *u8 *fp8e4nv" + routing,
                  I=512, K=2048, TOPK=8, BM=bm, BN=128 if bm == 64 else 32, BK=128 if bm == 64 else 256)
    bm, bn, warps = down
    bk, _, gm, store = nvfp4.down_tuning(2048, 512, pairs, bm)
    compile_sm120(nvfp4._grouped, operands + "*bf16 *bf16" + routing + " i32", warps,
                  N=2048, K=512, TOPK=8, BY_TOKEN=False, HALVES=False, MUL_W=False,
                  BM=bm, BN=bn, BK=bk, GM=gm, STORE=store)
