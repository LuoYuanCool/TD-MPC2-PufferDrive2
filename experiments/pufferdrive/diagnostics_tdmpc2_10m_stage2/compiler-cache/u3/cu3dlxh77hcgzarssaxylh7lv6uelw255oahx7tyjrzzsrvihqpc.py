# AOT ID: ['0_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._inductor.codegen.multi_kernel import MultiKernelCall
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/uj/cujnzvy47mm3gu6fcauiutmzcubandcqlhenoavt54uoi3hdu24p.py
# Topologically Sorted Source Nodes: [x_20, x_31], Original ATen: [aten.addmm]
# Source node to ATen node mapping:
#   x_20 => constant_pad_nd_default_71
#   x_31 => constant_pad_nd_default_67
# Graph fragment:
#   %constant_pad_nd_default_71 : [num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%permute_17, [0, 0, 0, 2]), kwargs = {})
#   %constant_pad_nd_default_67 : [num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%permute_26, [0, 0, 0, 2]), kwargs = {})
triton_poi_fused_addmm_0 = async_compile.triton('triton_poi_fused_addmm_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_addmm_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_addmm_0(in_ptr0, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 264192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 516)
    x1 = xindex // 516
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 514, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x0 + 514*x1), xmask & tmp2, other=0.0)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
    tl.store(out_ptr1 + (x2), tmp3, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/oj/coj2pddn7ejwpmia2c4hfx54fq6bs3lj4ryybn4gyyzvjpjzb4yh.py
# Topologically Sorted Source Nodes: [x_42], Original ATen: [aten.addmm]
# Source node to ATen node mapping:
#   x_42 => constant_pad_nd_default_63
# Graph fragment:
#   %constant_pad_nd_default_63 : [num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%permute_35, [0, 0, 0, 2]), kwargs = {})
triton_poi_fused_addmm_1 = async_compile.triton('triton_poi_fused_addmm_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_addmm_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_addmm_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 264192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 516)
    x1 = xindex // 516
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 514, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x0 + 514*x1), xmask & tmp2, other=0.0)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/zm/czmg3oaqs24gbn34qgyzyorpgx3ifwyhqedtqkysfb2lfccin5b2.py
# Topologically Sorted Source Nodes: [layer_norm, input_1], Original ATen: [aten.native_layer_norm, aten.mish]
# Source node to ATen node mapping:
#   input_1 => exp, gt, log1p, mul_2, tanh, where
#   layer_norm => add, add_1, mul, mul_1, rsqrt, sub, var_mean
# Graph fragment:
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%addmm, [1]), kwargs = {correction: 0, keepdim: True})
#   %sub : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%addmm, %getitem_1), kwargs = {})
#   %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : [num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   %gt : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%add_1, 20), kwargs = {})
#   %exp : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%add_1,), kwargs = {})
#   %log1p : [num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp,), kwargs = {})
#   %where : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%gt, %add_1, %log1p), kwargs = {})
#   %tanh : [num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%where,), kwargs = {})
#   %mul_2 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, %tanh), kwargs = {})
triton_per_fused_mish_native_layer_norm_2 = async_compile.triton('triton_per_fused_mish_native_layer_norm_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mish_native_layer_norm_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': True, 'num_load': 3, 'num_reduction': 4, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_mish_native_layer_norm_2(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel):
    xnumel = 16
    XBLOCK: tl.constexpr = 1
    r0_numel = 256
    R0_BLOCK: tl.constexpr = 256
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[:]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 256*x0), None)
    tmp21 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [R0_BLOCK])
    tmp5 = triton_helpers.promote_to_tensor(tl.sum(tmp3, 0))
    tmp6 = tl.full([1], 256, tl.int32)
    tmp7 = tmp6.to(tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tmp1 - tmp8
    tmp10 = tmp9 * tmp9
    tmp11 = tl.broadcast_to(tmp10, [R0_BLOCK])
    tmp13 = triton_helpers.promote_to_tensor(tl.sum(tmp11, 0))
    tmp14 = tmp0 - tmp8
    tmp15 = 256.0
    tmp16 = (tmp13 / tmp15)
    tmp17 = 1e-05
    tmp18 = tmp16 + tmp17
    tmp19 = libdevice.rsqrt(tmp18)
    tmp20 = tmp14 * tmp19
    tmp22 = tmp20 * tmp21
    tmp24 = tmp22 + tmp23
    tmp25 = 20.0
    tmp26 = tmp24 > tmp25
    tmp27 = tl_math.exp(tmp24)
    tmp28 = libdevice.log1p(tmp27)
    tmp29 = tl.where(tmp26, tmp24, tmp28)
    tmp30 = libdevice.tanh(tmp29)
    tmp31 = tmp24 * tmp30
    tl.store(in_out_ptr0 + (r0_1 + 256*x0), tmp31, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/go/cgolc5ot2x65e2peyrt7jlhfkjgamuajuszsqgqg4uq4x4vrshoz.py
# Topologically Sorted Source Nodes: [eps_2], Original ATen: [aten.randn_like]
# Source node to ATen node mapping:
#   eps_2 => inductor_lookup_seed_default_2, inductor_random_default_13
# Graph fragment:
#   %inductor_lookup_seed_default_2 : [num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 2), kwargs = {})
#   %inductor_random_default_13 : [num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([16, 24, 2], %inductor_lookup_seed_default_2, randn), kwargs = {})
triton_poi_fused_randn_like_3 = async_compile.triton('triton_poi_fused_randn_like_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*fp32', 'load_seed_offset': 'i32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_randn_like_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 0, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_randn_like_3(in_ptr0, out_ptr0, load_seed_offset, xnumel, XBLOCK : tl.constexpr):
    xnumel = 768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = x0
    tmp2 = tl.randn(tmp0, (tmp1).to(tl.uint32))
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/6c/c6c4cjbywbshpu75asn2ps27yclmkfiremovwplnamy6ls72c2zg.py
# Topologically Sorted Source Nodes: [noise], Original ATen: [aten.randn]
# Source node to ATen node mapping:
#   noise => inductor_lookup_seed_default_3, inductor_random_default_12
# Graph fragment:
#   %inductor_lookup_seed_default_3 : [num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 3), kwargs = {})
#   %inductor_random_default_12 : [num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([3, 16, 488, 2], %inductor_lookup_seed_default_3, randn), kwargs = {})
triton_poi_fused_randn_4 = async_compile.triton('triton_poi_fused_randn_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*fp32', 'load_seed_offset': 'i32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_randn_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 0, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_randn_4(in_ptr0, out_ptr0, load_seed_offset, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46848
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = x0
    tmp2 = tl.randn(tmp0, (tmp1).to(tl.uint32))
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/64/c64m7c3xpc72syr3gcjuiodrq24yhg6upgiqbeugqebhzf4and6z.py
# Topologically Sorted Source Nodes: [eps_3], Original ATen: [aten.randn_like]
# Source node to ATen node mapping:
#   eps_3 => inductor_lookup_seed_default_4, inductor_random_default_11
# Graph fragment:
#   %inductor_lookup_seed_default_4 : [num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 4), kwargs = {})
#   %inductor_random_default_11 : [num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([16, 512, 2], %inductor_lookup_seed_default_4, randn), kwargs = {})
triton_poi_fused_randn_like_5 = async_compile.triton('triton_poi_fused_randn_like_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*fp32', 'load_seed_offset': 'i32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_randn_like_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 0, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_randn_like_5(in_ptr0, out_ptr0, load_seed_offset, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = x0
    tmp2 = tl.randn(tmp0, (tmp1).to(tl.uint32))
    tl.store(out_ptr0 + (x0), tmp2, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/iw/ciwiurdpnjq7fosl3ofgckyie53u2t6fbignod45vobeizeixx7s.py
# Topologically Sorted Source Nodes: [layer_norm_1], Original ATen: [aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_1 => add_2, add_3, mul_3, mul_4, rsqrt_1, sub_1, var_mean_1
# Graph fragment:
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%addmm_1, [1]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%addmm_1, %getitem_3), kwargs = {})
#   %add_2 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-05), kwargs = {})
#   %rsqrt_1 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul_3 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_4 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, %arg7_1), kwargs = {})
#   %add_3 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_4, %arg8_1), kwargs = {})
triton_per_fused_native_layer_norm_6 = async_compile.triton('triton_per_fused_native_layer_norm_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_native_layer_norm_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': True, 'num_load': 3, 'num_reduction': 4, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_6(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel):
    xnumel = 16
    XBLOCK: tl.constexpr = 1
    r0_numel = 512
    R0_BLOCK: tl.constexpr = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[:]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), None)
    tmp21 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [R0_BLOCK])
    tmp5 = triton_helpers.promote_to_tensor(tl.sum(tmp3, 0))
    tmp6 = tl.full([1], 512, tl.int32)
    tmp7 = tmp6.to(tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tmp1 - tmp8
    tmp10 = tmp9 * tmp9
    tmp11 = tl.broadcast_to(tmp10, [R0_BLOCK])
    tmp13 = triton_helpers.promote_to_tensor(tl.sum(tmp11, 0))
    tmp14 = tmp0 - tmp8
    tmp15 = 512.0
    tmp16 = (tmp13 / tmp15)
    tmp17 = 1e-05
    tmp18 = tmp16 + tmp17
    tmp19 = libdevice.rsqrt(tmp18)
    tmp20 = tmp14 * tmp19
    tmp22 = tmp20 * tmp21
    tmp24 = tmp22 + tmp23
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp24, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/bp/cbpl3p5cfmpubqsljclb63rm5a6bqx23ibvb63kpvb3a2qsytz36.py
# Topologically Sorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
# Graph fragment:
#   %prepare_softmax_online_default_44 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view, -1), kwargs = {})
triton_per_fused_7 = async_compile.triton('triton_per_fused_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 1, 'num_reduction': 4, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_7(in_ptr0, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
    r0_numel = 8
    R0_BLOCK: tl.constexpr = 8
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 8*x0), xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, float("-inf"))
    tmp6 = triton_helpers.max2(tmp5, 1)[:, None]
    tmp7 = tmp1 - tmp6
    tmp8 = tl_math.exp(tmp7)
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp6, xmask)
    tl.store(out_ptr1 + (x0), tmp12, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/qw/cqwx3zpc5ysrjlw6lwumnqmp25fkluj3o7skaek76r5lt2vkjthq.py
# Topologically Sorted Source Nodes: [x_4, z], Original ATen: [aten.clone, aten.cat]
# Source node to ATen node mapping:
#   x_4 => clone
#   z => cat
# Graph fragment:
#   %clone : [num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %cat : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %tanh_5], -1), kwargs = {})
triton_poi_fused_cat_clone_8 = async_compile.triton('triton_poi_fused_cat_clone_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_clone_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 3, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_clone_8(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = (xindex % 512)
    x2 = xindex // 12288
    x3 = xindex
    x1 = ((xindex // 512) % 24)
    tmp0 = tl.load(in_ptr0 + (x0 + 512*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (64*x2 + (x0 // 8)), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (64*x2 + (x0 // 8)), None, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp3 = tl_math.exp(tmp2)
    tmp5 = (tmp3 / tmp4)
    tl.store(out_ptr0 + (x3), tmp5, None)
    tl.store(out_ptr1 + (x0 + 514*x1 + 12352*x2), tmp5, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/lz/clzvs2c6o6wuzjqxn2v7idkjgcfonu32w5eyttr2df6i2mjueoft.py
# Topologically Sorted Source Nodes: [x_4, layer_norm_2, input_3], Original ATen: [aten.add, aten.native_layer_norm, aten.mish]
# Source node to ATen node mapping:
#   input_3 => exp_2, gt_1, log1p_1, mul_7, tanh_1, where_1
#   layer_norm_2 => add_5, add_6, mul_5, mul_6, rsqrt_2, sub_3, var_mean_2
#   x_4 => add_4
# Graph fragment:
#   %add_4 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_3, %arg10_1), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_4, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_4, %getitem_5), kwargs = {})
#   %add_5 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-05), kwargs = {})
#   %rsqrt_2 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_5,), kwargs = {})
#   %mul_5 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_2), kwargs = {})
#   %mul_6 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, %arg11_1), kwargs = {})
#   %add_6 : [num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %arg12_1), kwargs = {})
#   %gt_1 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%add_6, 20), kwargs = {})
#   %exp_2 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%add_6,), kwargs = {})
#   %log1p_1 : [num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp_2,), kwargs = {})
#   %where_1 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%gt_1, %add_6, %log1p_1), kwargs = {})
#   %tanh_1 : [num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%where_1,), kwargs = {})
#   %mul_7 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_6, %tanh_1), kwargs = {})
triton_per_fused_add_mish_native_layer_norm_9 = async_compile.triton('triton_per_fused_add_mish_native_layer_norm_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_mish_native_layer_norm_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': True, 'num_load': 4, 'num_reduction': 4, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_add_mish_native_layer_norm_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel):
    xnumel = 384
    XBLOCK: tl.constexpr = 1
    r0_numel = 512
    R0_BLOCK: tl.constexpr = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[:]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), None)
    tmp1 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp3, [R0_BLOCK])
    tmp7 = triton_helpers.promote_to_tensor(tl.sum(tmp5, 0))
    tmp8 = tl.full([1], 512, tl.int32)
    tmp9 = tmp8.to(tl.float32)
    tmp10 = (tmp7 / tmp9)
    tmp11 = tmp3 - tmp10
    tmp12 = tmp11 * tmp11
    tmp13 = tl.broadcast_to(tmp12, [R0_BLOCK])
    tmp15 = triton_helpers.promote_to_tensor(tl.sum(tmp13, 0))
    tmp16 = tmp2 - tmp10
    tmp17 = 512.0
    tmp18 = (tmp15 / tmp17)
    tmp19 = 1e-05
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp16 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tmp27 = 20.0
    tmp28 = tmp26 > tmp27
    tmp29 = tl_math.exp(tmp26)
    tmp30 = libdevice.log1p(tmp29)
    tmp31 = tl.where(tmp28, tmp26, tmp30)
    tmp32 = libdevice.tanh(tmp31)
    tmp33 = tmp26 * tmp32
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp33, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/db/cdbpuouqcggryadltl6nq4duxg2amvmowo3sr3laqwoirsllbhho.py
# Topologically Sorted Source Nodes: [layer_norm_3, input_4], Original ATen: [aten.native_layer_norm, aten.mish]
# Source node to ATen node mapping:
#   input_4 => exp_3, gt_2, log1p_2, mul_10, tanh_2, where_2
#   layer_norm_3 => add_7, add_8, mul_8, mul_9, rsqrt_3, sub_4, var_mean_3
# Graph fragment:
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_5, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_5, %getitem_7), kwargs = {})
#   %add_7 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-05), kwargs = {})
#   %rsqrt_3 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %mul_8 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_3), kwargs = {})
#   %mul_9 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %arg15_1), kwargs = {})
#   %add_8 : [num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %arg16_1), kwargs = {})
#   %gt_2 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%add_8, 20), kwargs = {})
#   %exp_3 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%add_8,), kwargs = {})
#   %log1p_2 : [num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp_3,), kwargs = {})
#   %where_2 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%gt_2, %add_8, %log1p_2), kwargs = {})
#   %tanh_2 : [num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%where_2,), kwargs = {})
#   %mul_10 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_8, %tanh_2), kwargs = {})
triton_per_fused_mish_native_layer_norm_10 = async_compile.triton('triton_per_fused_mish_native_layer_norm_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mish_native_layer_norm_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': True, 'num_load': 3, 'num_reduction': 4, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_mish_native_layer_norm_10(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel):
    xnumel = 384
    XBLOCK: tl.constexpr = 1
    r0_numel = 512
    R0_BLOCK: tl.constexpr = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[:]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), None)
    tmp21 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [R0_BLOCK])
    tmp5 = triton_helpers.promote_to_tensor(tl.sum(tmp3, 0))
    tmp6 = tl.full([1], 512, tl.int32)
    tmp7 = tmp6.to(tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tmp1 - tmp8
    tmp10 = tmp9 * tmp9
    tmp11 = tl.broadcast_to(tmp10, [R0_BLOCK])
    tmp13 = triton_helpers.promote_to_tensor(tl.sum(tmp11, 0))
    tmp14 = tmp0 - tmp8
    tmp15 = 512.0
    tmp16 = (tmp13 / tmp15)
    tmp17 = 1e-05
    tmp18 = tmp16 + tmp17
    tmp19 = libdevice.rsqrt(tmp18)
    tmp20 = tmp14 * tmp19
    tmp22 = tmp20 * tmp21
    tmp24 = tmp22 + tmp23
    tmp25 = 20.0
    tmp26 = tmp24 > tmp25
    tmp27 = tl_math.exp(tmp24)
    tmp28 = libdevice.log1p(tmp27)
    tmp29 = tl.where(tmp26, tmp24, tmp28)
    tmp30 = libdevice.tanh(tmp29)
    tmp31 = tmp24 * tmp30
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp31, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/ha/chaihq5b3ay6kuyugyrnrcenrdka6cfvxrm4i47a64u7bop2ut7f.py
# Topologically Sorted Source Nodes: [eps, mul, tanh, add, mul_1, log_std_1, exp, mul_4, action, pi], Original ATen: [aten.randn_like, aten.mul, aten.tanh, aten.add, aten.exp]
# Source node to ATen node mapping:
#   action => add_11
#   add => add_9
#   eps => inductor_lookup_seed_default, inductor_random_default_15
#   exp => exp_4
#   log_std_1 => add_10
#   mul => mul_11
#   mul_1 => mul_12
#   mul_4 => mul_15
#   pi => tanh_5
#   tanh => tanh_3
# Graph fragment:
#   %inductor_lookup_seed_default : [num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 0), kwargs = {})
#   %inductor_random_default_15 : [num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([16, 24, 2], %inductor_lookup_seed_default, randn), kwargs = {})
#   %mul_11 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg20_1, 0.5), kwargs = {})
#   %tanh_3 : [num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%getitem_9,), kwargs = {})
#   %add_9 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%tanh_3, 1), kwargs = {})
#   %mul_12 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_11, %add_9), kwargs = {})
#   %add_10 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg19_1, %mul_12), kwargs = {})
#   %exp_4 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%add_10,), kwargs = {})
#   %mul_15 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%inductor_random_default_15, %exp_4), kwargs = {})
#   %add_11 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, %mul_15), kwargs = {})
#   %tanh_5 : [num_users=2] = call_function[target=torch.ops.aten.tanh.default](args = (%add_11,), kwargs = {})
triton_poi_fused_add_exp_mul_randn_like_tanh_11 = async_compile.triton('triton_poi_fused_add_exp_mul_randn_like_tanh_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*i64', 'in_ptr4': '*i64', 'out_ptr1': '*fp32', 'load_seed_offset': 'i32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_exp_mul_randn_like_tanh_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 6, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_exp_mul_randn_like_tanh_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, load_seed_offset, xnumel, XBLOCK : tl.constexpr):
    xnumel = 768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    x1 = (xindex % 2)
    x4 = xindex // 2
    x2 = ((xindex // 2) % 24)
    x3 = xindex // 48
    tmp3 = tl.load(in_ptr1 + (x1 + 4*x4), xmask)
    tmp4 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (0))
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK])
    tmp9 = tl.load(in_ptr4 + (0))
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK])
    tmp14 = tl.load(in_ptr1 + (2 + x1 + 4*x4), xmask)
    tmp15 = tl.load(in_ptr2 + (2 + x1), xmask, eviction_policy='evict_last')
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = x0
    tmp2 = tl.randn(tmp0, (tmp1).to(tl.uint32))
    tmp5 = tmp3 + tmp4
    tmp8 = tmp7.to(tl.float32)
    tmp11 = tmp10.to(tl.float32)
    tmp12 = 0.5
    tmp13 = tmp11 * tmp12
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.tanh(tmp16)
    tmp18 = 1.0
    tmp19 = tmp17 + tmp18
    tmp20 = tmp13 * tmp19
    tmp21 = tmp8 + tmp20
    tmp22 = tl_math.exp(tmp21)
    tmp23 = tmp2 * tmp22
    tmp24 = tmp5 + tmp23
    tmp25 = libdevice.tanh(tmp24)
    tl.store(out_ptr1 + (x1 + 514*x2 + 12352*x3), tmp25, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/ae/caejjcieo4az2matrvf2ivvckotmtoo4q5jwg36jyyglhcmx3d7t.py
# Topologically Sorted Source Nodes: [x_6], Original ATen: [aten.addmm]
# Source node to ATen node mapping:
#   x_6 => addmm_4
# Graph fragment:
#   %addmm_4 : [num_users=1] = call_function[target=torch.ops.aten.addmm.default](args = (%arg22_1, %view_8, %permute_5), kwargs = {})
triton_poi_fused_addmm_12 = async_compile.triton('triton_poi_fused_addmm_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_addmm_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_addmm_12(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 197376
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 514)
    x1 = xindex // 514
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 514*((x1 % 24)) + 12352*(x1 // 24)), xmask)
    tl.store(out_ptr0 + (x2), tmp0, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/wq/cwq6a4fycx6rt2nk5yp6vs6embybrodyltfai44jldn2l26budli.py
# Topologically Sorted Source Nodes: [layer_norm_6], Original ATen: [aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_6 => add_18, add_19, mul_23, mul_24, rsqrt_6, sub_11, var_mean_6
# Graph fragment:
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_13, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_11 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_13, %getitem_15), kwargs = {})
#   %add_18 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_14, 1e-05), kwargs = {})
#   %rsqrt_6 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_18,), kwargs = {})
#   %mul_23 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %rsqrt_6), kwargs = {})
#   %mul_24 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_23, %arg31_1), kwargs = {})
#   %add_19 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_24, %arg32_1), kwargs = {})
triton_per_fused_native_layer_norm_13 = async_compile.triton('triton_per_fused_native_layer_norm_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_native_layer_norm_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': True, 'num_load': 3, 'num_reduction': 4, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_13(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel):
    xnumel = 384
    XBLOCK: tl.constexpr = 1
    r0_numel = 512
    R0_BLOCK: tl.constexpr = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[:]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), None)
    tmp21 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [R0_BLOCK])
    tmp5 = triton_helpers.promote_to_tensor(tl.sum(tmp3, 0))
    tmp6 = tl.full([1], 512, tl.int32)
    tmp7 = tmp6.to(tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tmp1 - tmp8
    tmp10 = tmp9 * tmp9
    tmp11 = tl.broadcast_to(tmp10, [R0_BLOCK])
    tmp13 = triton_helpers.promote_to_tensor(tl.sum(tmp11, 0))
    tmp14 = tmp0 - tmp8
    tmp15 = 512.0
    tmp16 = (tmp13 / tmp15)
    tmp17 = 1e-05
    tmp18 = tmp16 + tmp17
    tmp19 = libdevice.rsqrt(tmp18)
    tmp20 = tmp14 * tmp19
    tmp22 = tmp20 * tmp21
    tmp24 = tmp22 + tmp23
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp24, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/xq/cxqacjjaxe4ywuorrtlf3zj4wkk4vwzbmm5spddvvajtyw5s2mux.py
# Topologically Sorted Source Nodes: [x_10, z_1], Original ATen: [aten._softmax, aten.cat]
# Source node to ATen node mapping:
#   x_10 => div_2
#   z_1 => cat_1
# Graph fragment:
#   %prepare_softmax_online_default_43 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_14, -1), kwargs = {})
#   %sub_tensor_44 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_14, %getitem_444), kwargs = {})
#   %exp_default_43 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_44,), kwargs = {})
#   %div_2 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_43, %getitem_445), kwargs = {})
#   %cat_1 : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_15, %tanh_12], -1), kwargs = {})
triton_per_fused__softmax_cat_14 = async_compile.triton('triton_per_fused__softmax_cat_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32768, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__softmax_cat_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 1, 'num_reduction': 4, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused__softmax_cat_14(in_out_ptr0, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 24576
    r0_numel = 8
    R0_BLOCK: tl.constexpr = 8
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    x2 = (xindex % 64)
    x3 = ((xindex // 64) % 24)
    x4 = xindex // 1536
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 8*x0), None)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = triton_helpers.max2(tmp3, 1)[:, None]
    tmp6 = tmp1 - tmp5
    tmp7 = tl_math.exp(tmp6)
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp10 = tl.sum(tmp8, 1)[:, None]
    tmp11 = tmp0 - tmp5
    tmp12 = tl_math.exp(tmp11)
    tmp13 = (tmp12 / tmp10)
    tl.store(in_out_ptr0 + (r0_1 + 8*x0), tmp13, None)
    tl.store(out_ptr2 + (r0_1 + 8*x2 + 514*x3 + 12352*x4), tmp13, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/gx/cgxc66ebaznmvou2gkfk6b67h2wtkweeelso6gurlcx6lygnf5zw.py
# Topologically Sorted Source Nodes: [eps_1, mul_6, tanh_3, add_5, mul_7, log_std_3, exp_1, mul_10, action_1, pi_1], Original ATen: [aten.randn_like, aten.mul, aten.tanh, aten.add, aten.exp]
# Source node to ATen node mapping:
#   action_1 => add_26
#   add_5 => add_24
#   eps_1 => inductor_lookup_seed_default_1, inductor_random_default_14
#   exp_1 => exp_10
#   log_std_3 => add_25
#   mul_10 => mul_35
#   mul_6 => mul_31
#   mul_7 => mul_32
#   pi_1 => tanh_12
#   tanh_3 => tanh_10
# Graph fragment:
#   %inductor_lookup_seed_default_1 : [num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 1), kwargs = {})
#   %inductor_random_default_14 : [num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([16, 24, 2], %inductor_lookup_seed_default_1, randn), kwargs = {})
#   %mul_31 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg20_1, 0.5), kwargs = {})
#   %tanh_10 : [num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%getitem_21,), kwargs = {})
#   %add_24 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%tanh_10, 1), kwargs = {})
#   %mul_32 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_31, %add_24), kwargs = {})
#   %add_25 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg19_1, %mul_32), kwargs = {})
#   %exp_10 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%add_25,), kwargs = {})
#   %mul_35 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%inductor_random_default_14, %exp_10), kwargs = {})
#   %add_26 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_20, %mul_35), kwargs = {})
#   %tanh_12 : [num_users=2] = call_function[target=torch.ops.aten.tanh.default](args = (%add_26,), kwargs = {})
triton_poi_fused_add_exp_mul_randn_like_tanh_15 = async_compile.triton('triton_poi_fused_add_exp_mul_randn_like_tanh_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*i64', 'in_ptr4': '*i64', 'out_ptr1': '*fp32', 'load_seed_offset': 'constexpr', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {'load_seed_offset': 1}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_exp_mul_randn_like_tanh_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 6, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_exp_mul_randn_like_tanh_15(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, load_seed_offset, xnumel, XBLOCK : tl.constexpr):
    xnumel = 768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    x1 = (xindex % 2)
    x4 = xindex // 2
    x2 = ((xindex // 2) % 24)
    x3 = xindex // 48
    tmp3 = tl.load(in_ptr1 + (x1 + 4*x4), xmask)
    tmp4 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (0))
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK])
    tmp9 = tl.load(in_ptr4 + (0))
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK])
    tmp14 = tl.load(in_ptr1 + (2 + x1 + 4*x4), xmask)
    tmp15 = tl.load(in_ptr2 + (2 + x1), xmask, eviction_policy='evict_last')
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = x0
    tmp2 = tl.randn(tmp0, (tmp1).to(tl.uint32))
    tmp5 = tmp3 + tmp4
    tmp8 = tmp7.to(tl.float32)
    tmp11 = tmp10.to(tl.float32)
    tmp12 = 0.5
    tmp13 = tmp11 * tmp12
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.tanh(tmp16)
    tmp18 = 1.0
    tmp19 = tmp17 + tmp18
    tmp20 = tmp13 * tmp19
    tmp21 = tmp8 + tmp20
    tmp22 = tl_math.exp(tmp21)
    tmp23 = tmp2 * tmp22
    tmp24 = tmp5 + tmp23
    tmp25 = libdevice.tanh(tmp24)
    tl.store(out_ptr1 + (x1 + 514*x2 + 12352*x3), tmp25, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/d7/cd7efmijq4rd6t5jyumlipjq7y5fe43t5hpx3iiwrudx4noq2eac.py
# Topologically Sorted Source Nodes: [x_17], Original ATen: [aten._softmax]
# Source node to ATen node mapping:
#   x_17 => div_4
# Graph fragment:
#   %prepare_softmax_online_default_42 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_28, -1), kwargs = {})
#   %sub_tensor_43 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_28, %getitem_442), kwargs = {})
#   %exp_default_42 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_43,), kwargs = {})
#   %div_4 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_42, %getitem_443), kwargs = {})
triton_per_fused__softmax_16 = async_compile.triton('triton_per_fused__softmax_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32768, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__softmax_16', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 1, 'num_reduction': 4, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused__softmax_16(in_out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 24576
    r0_numel = 8
    R0_BLOCK: tl.constexpr = 8
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 8*x0), None)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = triton_helpers.max2(tmp3, 1)[:, None]
    tmp6 = tmp1 - tmp5
    tmp7 = tl_math.exp(tmp6)
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp10 = tl.sum(tmp8, 1)[:, None]
    tmp11 = tmp0 - tmp5
    tmp12 = tl_math.exp(tmp11)
    tmp13 = (tmp12 / tmp10)
    tl.store(in_out_ptr0 + (r0_1 + 8*x0), tmp13, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/jh/cjhl47ws6wy3jc3hadgjpsflwqrbxdtbxu7xa5zxzor567y75r2q.py
# Topologically Sorted Source Nodes: [pi_actions, actions_1, actions_2, actions_3, actions_4, actions_5], Original ATen: [aten.stack, aten.cat]
# Source node to ATen node mapping:
#   actions_1 => cat_12
#   actions_2 => cat_20
#   actions_3 => cat_28
#   actions_4 => cat_36
#   actions_5 => cat_44
#   pi_actions => cat_2
# Graph fragment:
#   %cat_2 : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%tanh_5, %tanh_12, %tanh_19],), kwargs = {})
#   %cat_12 : [num_users=7] = call_function[target=torch.ops.aten.cat.default](args = ([%view_36, %clamp_max_5], 2), kwargs = {})
#   %cat_20 : [num_users=7] = call_function[target=torch.ops.aten.cat.default](args = ([%view_36, %clamp_max_10], 2), kwargs = {})
#   %cat_28 : [num_users=7] = call_function[target=torch.ops.aten.cat.default](args = ([%view_36, %clamp_max_15], 2), kwargs = {})
#   %cat_36 : [num_users=7] = call_function[target=torch.ops.aten.cat.default](args = ([%view_36, %clamp_max_20], 2), kwargs = {})
#   %cat_44 : [num_users=8] = call_function[target=torch.ops.aten.cat.default](args = ([%view_36, %clamp_max_25], 2), kwargs = {})
triton_poi_fused_cat_stack_17 = async_compile.triton('triton_poi_fused_cat_stack_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*i64', 'in_ptr6': '*i64', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_stack_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 9, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_stack_17(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2304
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex // 48
    x0 = (xindex % 2)
    x1 = ((xindex // 2) % 24)
    x3 = (xindex % 48)
    x5 = xindex
    tmp0 = x2
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 16, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + 514*x1 + 12352*(x2)), xmask & tmp4, other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 32, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tmp6 & tmp8
    tmp10 = tl.load(in_ptr1 + (x0 + 514*x1 + 12352*((-16) + x2)), xmask & tmp9, other=0.0)
    tmp11 = tmp0 >= tmp7
    tmp12 = tl.full([1], 48, tl.int64)
    tmp13 = tmp0 < tmp12
    tmp14 = tl.load(in_ptr2 + (x0 + 4*x1 + 96*((-32) + x2)), xmask & tmp11, other=0.0)
    tmp15 = tl.load(in_ptr3 + (x0), xmask & tmp11, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp14 + tmp15
    tmp17 = tl.load(in_ptr4 + (x3 + 48*((-32) + x2)), xmask & tmp11, other=0.0)
    tmp18 = tl.load(in_ptr5 + (0))
    tmp19 = tl.broadcast_to(tmp18, [XBLOCK])
    tmp20 = tl.where(tmp11, tmp19, 0)
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tl.load(in_ptr6 + (0))
    tmp23 = tl.broadcast_to(tmp22, [XBLOCK])
    tmp24 = tl.where(tmp11, tmp23, 0)
    tmp25 = tmp24.to(tl.float32)
    tmp26 = 0.5
    tmp27 = tmp25 * tmp26
    tmp28 = tl.load(in_ptr2 + (2 + x0 + 4*x1 + 96*((-32) + x2)), xmask & tmp11, other=0.0)
    tmp29 = tl.load(in_ptr3 + (2 + x0), xmask & tmp11, eviction_policy='evict_last', other=0.0)
    tmp30 = tmp28 + tmp29
    tmp31 = libdevice.tanh(tmp30)
    tmp32 = 1.0
    tmp33 = tmp31 + tmp32
    tmp34 = tmp27 * tmp33
    tmp35 = tmp21 + tmp34
    tmp36 = tl_math.exp(tmp35)
    tmp37 = tmp17 * tmp36
    tmp38 = tmp16 + tmp37
    tmp39 = libdevice.tanh(tmp38)
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp11, tmp39, tmp40)
    tmp42 = tl.where(tmp9, tmp10, tmp41)
    tmp43 = tl.where(tmp4, tmp5, tmp42)
    tl.store(out_ptr0 + (x5), tmp43, xmask)
    tl.store(out_ptr1 + (x3 + 1024*x2), tmp43, xmask)
    tl.store(out_ptr2 + (x3 + 1024*x2), tmp43, xmask)
    tl.store(out_ptr3 + (x3 + 1024*x2), tmp43, xmask)
    tl.store(out_ptr4 + (x3 + 1024*x2), tmp43, xmask)
    tl.store(out_ptr5 + (x3 + 1024*x2), tmp43, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/bi/cbioj376ld2eukd47xl6dl5k5ba2r4len55lu3zq25rtv5zquf2z.py
# Topologically Sorted Source Nodes: [actions], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   actions => cat_4
# Graph fragment:
#   %cat_4 : [num_users=7] = call_function[target=torch.ops.aten.cat.default](args = ([%view_36, %clamp_max], 2), kwargs = {})
triton_poi_fused_cat_18 = async_compile.triton('triton_poi_fused_cat_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i1', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_18(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x1 = ((xindex // 2) % 512)
    x0 = (xindex % 2)
    x4 = xindex // 1024
    x2 = ((xindex // 1024) % 16)
    x3 = xindex // 16384
    x5 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 24, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + 2*(x1) + 48*x4), tmp4, other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 512, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (x2), tmp6, eviction_policy='evict_last', other=0.0).to(tl.int1)
    tmp10 = x3
    tmp11 = tl.full([1], 0, tl.int64)
    tmp12 = tmp10 >= tmp11
    tmp13 = tl.full([1], 2, tl.int64)
    tmp14 = tmp10 < tmp13
    tmp15 = tmp14 & tmp6
    tmp16 = tl.load(in_ptr2 + (32 + x0 + 2*x2 + 32*(x3)), tmp15, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp10 >= tmp13
    tmp18 = tl.full([1], 3, tl.int64)
    tmp19 = tmp10 < tmp18
    tmp20 = tmp17 & tmp6
    tmp21 = 0.0
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp20, tmp21, tmp22)
    tmp24 = tl.where(tmp14, tmp16, tmp23)
    tmp25 = 0.0
    tmp26 = tl.where(tmp9, tmp25, tmp24)
    tmp27 = tl.load(in_ptr3 + (x0 + 2*((-24) + x1) + 976*x4), tmp6, other=0.0)
    tmp28 = 2.0
    tmp29 = tmp28 * tmp27
    tmp30 = tmp26 + tmp29
    tmp31 = -1.0
    tmp32 = triton_helpers.maximum(tmp30, tmp31)
    tmp33 = 1.0
    tmp34 = triton_helpers.minimum(tmp32, tmp33)
    tmp35 = tl.full(tmp34.shape, 0.0, tmp34.dtype)
    tmp36 = tl.where(tmp6, tmp34, tmp35)
    tmp37 = tl.where(tmp4, tmp5, tmp36)
    tl.store(out_ptr0 + (x5), tmp37, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/k3/ck3aqjrfxlht47bx3y3btaaxa7kbm67o424ct3h3cftma23ae3g3.py
# Topologically Sorted Source Nodes: [z_3, z_4], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   z_3 => cat_5
#   z_4 => cat_6
# Graph fragment:
#   %cat_5 : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_1, %select], -1), kwargs = {})
#   %cat_6 : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_1, %select_1], -1), kwargs = {})
triton_poi_fused_cat_19 = async_compile.triton('triton_poi_fused_cat_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4210688
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = (xindex % 514)
    x2 = xindex // 263168
    x3 = xindex // 514
    x4 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 512, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (512*x2 + (((x0) % 512))), tmp4, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr1 + (64*x2 + ((((x0) // 8) % 64))), tmp4, eviction_policy='evict_last', other=0.0)
    tmp7 = tmp5 - tmp6
    tmp8 = tl_math.exp(tmp7)
    tmp9 = tl.load(in_ptr2 + (64*x2 + ((((x0) // 8) % 64))), tmp4, eviction_policy='evict_last', other=0.0)
    tmp10 = (tmp8 / tmp9)
    tmp11 = tl.full(tmp10.shape, 0.0, tmp10.dtype)
    tmp12 = tl.where(tmp4, tmp10, tmp11)
    tmp13 = tmp0 >= tmp3
    tmp14 = tl.full([1], 514, tl.int64)
    tmp15 = tmp0 < tmp14
    tmp16 = tl.load(in_ptr3 + (2*x3 + ((-512) + x0)), tmp13, eviction_policy='evict_last', other=0.0)
    tmp17 = tl.where(tmp4, tmp12, tmp16)
    tl.store(out_ptr0 + (x4), tmp17, None)
    tl.store(out_ptr1 + (x4), tmp17, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/lw/clwjszxb7fmpvnjizst2ywsfhiro2mmnqxiatsqne7hcz6fdc53m.py
# Topologically Sorted Source Nodes: [x_20], Original ATen: [aten.addmm]
# Source node to ATen node mapping:
#   x_20 => constant_pad_nd_default_70
# Graph fragment:
#   %constant_pad_nd_default_70 : [num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_37, [0, 2, 0, 0]), kwargs = {})
triton_poi_fused_addmm_20 = async_compile.triton('triton_poi_fused_addmm_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_addmm_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_addmm_20(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4227072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = (xindex % 516)
    x1 = xindex // 516
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 514, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x0 + 514*x1), tmp2, other=0.0)
    tl.store(out_ptr0 + (x2), tmp3, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/rf/crftpceitzzaxes4budewpae3hxacadknq6sear5wkiuovfug2mi.py
# Topologically Sorted Source Nodes: [layer_norm_16, input_21], Original ATen: [aten.native_layer_norm, aten.mish]
# Source node to ATen node mapping:
#   input_21 => exp_21, gt_13, log1p_13, mul_70, tanh_22, where_15
#   layer_norm_16 => add_50, add_51, mul_68, mul_69, rsqrt_16, sub_35, var_mean_16
# Graph fragment:
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_44, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_35 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_44, %getitem_39), kwargs = {})
#   %add_50 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_38, 1e-05), kwargs = {})
#   %rsqrt_16 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_50,), kwargs = {})
#   %mul_68 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_35, %rsqrt_16), kwargs = {})
#   %mul_69 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_68, %arg23_1), kwargs = {})
#   %add_51 : [num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_69, %arg24_1), kwargs = {})
#   %gt_13 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%add_51, 20), kwargs = {})
#   %exp_21 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%add_51,), kwargs = {})
#   %log1p_13 : [num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp_21,), kwargs = {})
#   %where_15 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%gt_13, %add_51, %log1p_13), kwargs = {})
#   %tanh_22 : [num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%where_15,), kwargs = {})
#   %mul_70 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_51, %tanh_22), kwargs = {})
triton_per_fused_mish_native_layer_norm_21 = async_compile.triton('triton_per_fused_mish_native_layer_norm_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mish_native_layer_norm_21', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': True, 'num_load': 3, 'num_reduction': 4, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_mish_native_layer_norm_21(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel):
    xnumel = 8192
    XBLOCK: tl.constexpr = 1
    r0_numel = 512
    R0_BLOCK: tl.constexpr = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[:]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), None)
    tmp21 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [R0_BLOCK])
    tmp5 = triton_helpers.promote_to_tensor(tl.sum(tmp3, 0))
    tmp6 = tl.full([1], 512, tl.int32)
    tmp7 = tmp6.to(tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tmp1 - tmp8
    tmp10 = tmp9 * tmp9
    tmp11 = tl.broadcast_to(tmp10, [R0_BLOCK])
    tmp13 = triton_helpers.promote_to_tensor(tl.sum(tmp11, 0))
    tmp14 = tmp0 - tmp8
    tmp15 = 512.0
    tmp16 = (tmp13 / tmp15)
    tmp17 = 1e-05
    tmp18 = tmp16 + tmp17
    tmp19 = libdevice.rsqrt(tmp18)
    tmp20 = tmp14 * tmp19
    tmp22 = tmp20 * tmp21
    tmp24 = tmp22 + tmp23
    tmp25 = 20.0
    tmp26 = tmp24 > tmp25
    tmp27 = tl_math.exp(tmp24)
    tmp28 = libdevice.log1p(tmp27)
    tmp29 = tl.where(tmp26, tmp24, tmp28)
    tmp30 = libdevice.tanh(tmp29)
    tmp31 = tmp24 * tmp30
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp31, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/dv/cdvpxfk6yvfcamyev4wbpbbmb5tgvmb4l2fpchzp4bykmprqsaan.py
# Topologically Sorted Source Nodes: [layer_norm_18], Original ATen: [aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_18 => add_54, add_55, mul_74, mul_75, rsqrt_18, sub_37, var_mean_18
# Graph fragment:
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_48, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_37 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_48, %getitem_43), kwargs = {})
#   %add_54 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_42, 1e-05), kwargs = {})
#   %rsqrt_18 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_54,), kwargs = {})
#   %mul_74 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %rsqrt_18), kwargs = {})
#   %mul_75 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_74, %arg31_1), kwargs = {})
#   %add_55 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_75, %arg32_1), kwargs = {})
triton_per_fused_native_layer_norm_22 = async_compile.triton('triton_per_fused_native_layer_norm_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_native_layer_norm_22', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': True, 'num_load': 3, 'num_reduction': 4, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_22(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel):
    xnumel = 8192
    XBLOCK: tl.constexpr = 1
    r0_numel = 512
    R0_BLOCK: tl.constexpr = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[:]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), None)
    tmp21 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [R0_BLOCK])
    tmp5 = triton_helpers.promote_to_tensor(tl.sum(tmp3, 0))
    tmp6 = tl.full([1], 512, tl.int32)
    tmp7 = tmp6.to(tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tmp1 - tmp8
    tmp10 = tmp9 * tmp9
    tmp11 = tl.broadcast_to(tmp10, [R0_BLOCK])
    tmp13 = triton_helpers.promote_to_tensor(tl.sum(tmp11, 0))
    tmp14 = tmp0 - tmp8
    tmp15 = 512.0
    tmp16 = (tmp13 / tmp15)
    tmp17 = 1e-05
    tmp18 = tmp16 + tmp17
    tmp19 = libdevice.rsqrt(tmp18)
    tmp20 = tmp14 * tmp19
    tmp22 = tmp20 * tmp21
    tmp24 = tmp22 + tmp23
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp24, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/55/c55tjne3tfrz5kvj6ph63y6dzmyo2tyg7jbaw3v7wumc4flqo2z4.py
# Topologically Sorted Source Nodes: [x_28], Original ATen: [aten._softmax]
# Source node to ATen node mapping:
#   x_28 => div_7
# Graph fragment:
#   %prepare_softmax_online_default_41 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_49, -1), kwargs = {})
#   %sub_tensor_42 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_49, %getitem_440), kwargs = {})
#   %exp_default_41 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_42,), kwargs = {})
#   %div_7 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_41, %getitem_441), kwargs = {})
triton_per_fused__softmax_23 = async_compile.triton('triton_per_fused__softmax_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 524288, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__softmax_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 1, 'num_reduction': 4, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused__softmax_23(in_out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 524288
    r0_numel = 8
    R0_BLOCK: tl.constexpr = 8
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 8*x0), None)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = triton_helpers.max2(tmp3, 1)[:, None]
    tmp6 = tmp1 - tmp5
    tmp7 = tl_math.exp(tmp6)
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp10 = tl.sum(tmp8, 1)[:, None]
    tmp11 = tmp0 - tmp5
    tmp12 = tl_math.exp(tmp11)
    tmp13 = (tmp12 / tmp10)
    tl.store(in_out_ptr0 + (r0_1 + 8*x0), tmp13, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/iz/cizj6oywkz6cxadhwtpyhaub4lymq7nk3d64ntx33rh7uvc63gho.py
# Topologically Sorted Source Nodes: [z_5, z_6], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   z_5 => cat_7
#   z_6 => cat_8
# Graph fragment:
#   %cat_7 : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_50, %select_2], -1), kwargs = {})
#   %cat_8 : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_50, %select_3], -1), kwargs = {})
triton_poi_fused_cat_24 = async_compile.triton('triton_poi_fused_cat_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_24', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 2, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_24(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4210688
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = (xindex % 514)
    x1 = xindex // 514
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 512, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (512*x1 + (((x0) % 512))), tmp4, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 514, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (16384 + 2*x1 + ((-512) + x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.where(tmp4, tmp5, tmp9)
    tl.store(out_ptr0 + (x2), tmp10, None)
    tl.store(out_ptr1 + (x2), tmp10, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/6y/c6yi7l6hu7xlholmpu7h4cyklwpyg4gck6wdf5avzvwibyctrkkc.py
# Topologically Sorted Source Nodes: [layer_norm_14, input_18, layer_norm_21, input_27], Original ATen: [aten.native_layer_norm, aten.mish]
# Source node to ATen node mapping:
#   input_18 => exp_17, gt_11, log1p_11, mul_60, tanh_20, where_12
#   input_27 => exp_26, gt_18, log1p_17, mul_86, tanh_26, where_19
#   layer_norm_14 => add_45, add_46, mul_58, mul_59, rsqrt_14, sub_29, var_mean_14
#   layer_norm_21 => add_62, add_63, mul_84, mul_85, rsqrt_21, sub_42, var_mean_21
# Graph fragment:
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_38, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_29 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_38, %getitem_35), kwargs = {})
#   %add_45 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_34, 1e-05), kwargs = {})
#   %rsqrt_14 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_45,), kwargs = {})
#   %mul_58 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, %rsqrt_14), kwargs = {})
#   %mul_59 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_58, %arg37_1), kwargs = {})
#   %add_46 : [num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_59, %arg38_1), kwargs = {})
#   %gt_11 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%add_46, 20), kwargs = {})
#   %exp_17 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%add_46,), kwargs = {})
#   %log1p_11 : [num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp_17,), kwargs = {})
#   %where_12 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%gt_11, %add_46, %log1p_11), kwargs = {})
#   %tanh_20 : [num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%where_12,), kwargs = {})
#   %mul_60 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_46, %tanh_20), kwargs = {})
#   %var_mean_21 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_58, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_42 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_58, %getitem_49), kwargs = {})
#   %add_62 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_48, 1e-05), kwargs = {})
#   %rsqrt_21 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_62,), kwargs = {})
#   %mul_84 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %rsqrt_21), kwargs = {})
#   %mul_85 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_84, %arg37_1), kwargs = {})
#   %add_63 : [num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_85, %arg38_1), kwargs = {})
#   %gt_18 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%add_63, 20), kwargs = {})
#   %exp_26 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%add_63,), kwargs = {})
#   %log1p_17 : [num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp_26,), kwargs = {})
#   %where_19 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%gt_18, %add_63, %log1p_17), kwargs = {})
#   %tanh_26 : [num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%where_19,), kwargs = {})
#   %mul_86 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_63, %tanh_26), kwargs = {})
triton_per_fused_mish_native_layer_norm_25 = async_compile.triton('triton_per_fused_mish_native_layer_norm_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mish_native_layer_norm_25', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': True, 'num_load': 4, 'num_reduction': 8, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_mish_native_layer_norm_25(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, xnumel, r0_numel):
    xnumel = 8192
    XBLOCK: tl.constexpr = 1
    r0_numel = 512
    R0_BLOCK: tl.constexpr = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[:]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr1 + (r0_1 + 512*x0), None)
    tmp14 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), None)
    tmp33 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [R0_BLOCK])
    tmp5 = triton_helpers.promote_to_tensor(tl.sum(tmp3, 0))
    tmp6 = tl.full([1], 512, tl.int32)
    tmp7 = tmp6.to(tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tmp1 - tmp8
    tmp10 = tmp9 * tmp9
    tmp11 = tl.broadcast_to(tmp10, [R0_BLOCK])
    tmp13 = triton_helpers.promote_to_tensor(tl.sum(tmp11, 0))
    tmp15 = tl.broadcast_to(tmp14, [R0_BLOCK])
    tmp17 = tl.broadcast_to(tmp15, [R0_BLOCK])
    tmp19 = triton_helpers.promote_to_tensor(tl.sum(tmp17, 0))
    tmp20 = (tmp19 / tmp7)
    tmp21 = tmp15 - tmp20
    tmp22 = tmp21 * tmp21
    tmp23 = tl.broadcast_to(tmp22, [R0_BLOCK])
    tmp25 = triton_helpers.promote_to_tensor(tl.sum(tmp23, 0))
    tmp26 = tmp14 - tmp20
    tmp27 = 512.0
    tmp28 = (tmp25 / tmp27)
    tmp29 = 1e-05
    tmp30 = tmp28 + tmp29
    tmp31 = libdevice.rsqrt(tmp30)
    tmp32 = tmp26 * tmp31
    tmp34 = tmp32 * tmp33
    tmp36 = tmp34 + tmp35
    tmp37 = 20.0
    tmp38 = tmp36 > tmp37
    tmp39 = tl_math.exp(tmp36)
    tmp40 = libdevice.log1p(tmp39)
    tmp41 = tl.where(tmp38, tmp36, tmp40)
    tmp42 = libdevice.tanh(tmp41)
    tmp43 = tmp36 * tmp42
    tmp44 = tmp0 - tmp8
    tmp45 = (tmp13 / tmp27)
    tmp46 = tmp45 + tmp29
    tmp47 = libdevice.rsqrt(tmp46)
    tmp48 = tmp44 * tmp47
    tmp49 = tmp48 * tmp33
    tmp50 = tmp49 + tmp35
    tmp51 = tmp50 > tmp37
    tmp52 = tl_math.exp(tmp50)
    tmp53 = libdevice.log1p(tmp52)
    tmp54 = tl.where(tmp51, tmp50, tmp53)
    tmp55 = libdevice.tanh(tmp54)
    tmp56 = tmp50 * tmp55
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp43, None)
    tl.store(in_out_ptr1 + (r0_1 + 512*x0), tmp56, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/4m/c4mo5id5znnmpz6r2pt7if6glscy6bu24lexybyphgffee7ph3av.py
# Topologically Sorted Source Nodes: [z_7, z_8], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   z_7 => cat_9
#   z_8 => cat_10
# Graph fragment:
#   %cat_9 : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_70, %select_4], -1), kwargs = {})
#   %cat_10 : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_70, %select_5], -1), kwargs = {})
triton_poi_fused_cat_26 = async_compile.triton('triton_poi_fused_cat_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_26', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 2, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_26(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4210688
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = (xindex % 514)
    x1 = xindex // 514
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 512, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (512*x1 + (((x0) % 512))), tmp4, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 514, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (32768 + 2*x1 + ((-512) + x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.where(tmp4, tmp5, tmp9)
    tl.store(out_ptr0 + (x2), tmp10, None)
    tl.store(out_ptr1 + (x2), tmp10, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/yd/cydmpqg7gl5q3ixdfs7hfezufxp4wd32bgql6pptvoizw4l4g7tf.py
# Topologically Sorted Source Nodes: [layer_norm_15, layer_norm_22, layer_norm_29, input_19, input_28, input_37], Original ATen: [aten.native_layer_norm, aten.mish]
# Source node to ATen node mapping:
#   input_19 => exp_18, gt_12, log1p_12, mul_63, tanh_21, where_13
#   input_28 => exp_27, gt_19, log1p_18, mul_89, tanh_27, where_20
#   input_37 => exp_36, gt_26, log1p_24, mul_115, tanh_33, where_27
#   layer_norm_15 => add_47, add_48, mul_61, mul_62, rsqrt_15, sub_30, var_mean_15
#   layer_norm_22 => add_64, add_65, mul_87, mul_88, rsqrt_22, sub_43, var_mean_22
#   layer_norm_29 => add_81, add_82, mul_113, mul_114, rsqrt_29, sub_56, var_mean_29
# Graph fragment:
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_40, [2]), kwargs = {correction: 0, keepdim: True})
#   %var_mean_22 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_60, [2]), kwargs = {correction: 0, keepdim: True})
#   %var_mean_29 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_80, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_30 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_40, %getitem_37), kwargs = {})
#   %add_47 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_36, 1e-05), kwargs = {})
#   %rsqrt_15 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_47,), kwargs = {})
#   %mul_61 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_30, %rsqrt_15), kwargs = {})
#   %mul_62 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_61, %arg41_1), kwargs = {})
#   %add_48 : [num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_62, %arg42_1), kwargs = {})
#   %gt_12 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%add_48, 20), kwargs = {})
#   %exp_18 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%add_48,), kwargs = {})
#   %log1p_12 : [num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp_18,), kwargs = {})
#   %where_13 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%gt_12, %add_48, %log1p_12), kwargs = {})
#   %tanh_21 : [num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%where_13,), kwargs = {})
#   %mul_63 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_48, %tanh_21), kwargs = {})
#   %sub_43 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_60, %getitem_51), kwargs = {})
#   %add_64 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_50, 1e-05), kwargs = {})
#   %rsqrt_22 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_64,), kwargs = {})
#   %mul_87 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_43, %rsqrt_22), kwargs = {})
#   %mul_88 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_87, %arg41_1), kwargs = {})
#   %add_65 : [num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_88, %arg42_1), kwargs = {})
#   %gt_19 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%add_65, 20), kwargs = {})
#   %exp_27 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%add_65,), kwargs = {})
#   %log1p_18 : [num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp_27,), kwargs = {})
#   %where_20 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%gt_19, %add_65, %log1p_18), kwargs = {})
#   %tanh_27 : [num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%where_20,), kwargs = {})
#   %mul_89 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_65, %tanh_27), kwargs = {})
#   %sub_56 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_80, %getitem_65), kwargs = {})
#   %add_81 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_64, 1e-05), kwargs = {})
#   %rsqrt_29 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_81,), kwargs = {})
#   %mul_113 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_56, %rsqrt_29), kwargs = {})
#   %mul_114 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_113, %arg41_1), kwargs = {})
#   %add_82 : [num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_114, %arg42_1), kwargs = {})
#   %gt_26 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%add_82, 20), kwargs = {})
#   %exp_36 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%add_82,), kwargs = {})
#   %log1p_24 : [num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp_36,), kwargs = {})
#   %where_27 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%gt_26, %add_82, %log1p_24), kwargs = {})
#   %tanh_33 : [num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%where_27,), kwargs = {})
#   %mul_115 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_82, %tanh_33), kwargs = {})
triton_per_fused_mish_native_layer_norm_27 = async_compile.triton('triton_per_fused_mish_native_layer_norm_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mish_native_layer_norm_27', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2'], 'optimize_mem': True, 'no_x_dim': True, 'num_load': 5, 'num_reduction': 12, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_mish_native_layer_norm_27(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_ptr0, in_ptr1, xnumel, r0_numel):
    xnumel = 8192
    XBLOCK: tl.constexpr = 1
    r0_numel = 512
    R0_BLOCK: tl.constexpr = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[:]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), None)
    tmp14 = tl.load(in_out_ptr1 + (r0_1 + 512*x0), None)
    tmp26 = tl.load(in_out_ptr2 + (r0_1 + 512*x0), None)
    tmp45 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [R0_BLOCK])
    tmp5 = triton_helpers.promote_to_tensor(tl.sum(tmp3, 0))
    tmp6 = tl.full([1], 512, tl.int32)
    tmp7 = tmp6.to(tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tmp1 - tmp8
    tmp10 = tmp9 * tmp9
    tmp11 = tl.broadcast_to(tmp10, [R0_BLOCK])
    tmp13 = triton_helpers.promote_to_tensor(tl.sum(tmp11, 0))
    tmp15 = tl.broadcast_to(tmp14, [R0_BLOCK])
    tmp17 = tl.broadcast_to(tmp15, [R0_BLOCK])
    tmp19 = triton_helpers.promote_to_tensor(tl.sum(tmp17, 0))
    tmp20 = (tmp19 / tmp7)
    tmp21 = tmp15 - tmp20
    tmp22 = tmp21 * tmp21
    tmp23 = tl.broadcast_to(tmp22, [R0_BLOCK])
    tmp25 = triton_helpers.promote_to_tensor(tl.sum(tmp23, 0))
    tmp27 = tl.broadcast_to(tmp26, [R0_BLOCK])
    tmp29 = tl.broadcast_to(tmp27, [R0_BLOCK])
    tmp31 = triton_helpers.promote_to_tensor(tl.sum(tmp29, 0))
    tmp32 = (tmp31 / tmp7)
    tmp33 = tmp27 - tmp32
    tmp34 = tmp33 * tmp33
    tmp35 = tl.broadcast_to(tmp34, [R0_BLOCK])
    tmp37 = triton_helpers.promote_to_tensor(tl.sum(tmp35, 0))
    tmp38 = tmp0 - tmp8
    tmp39 = 512.0
    tmp40 = (tmp13 / tmp39)
    tmp41 = 1e-05
    tmp42 = tmp40 + tmp41
    tmp43 = libdevice.rsqrt(tmp42)
    tmp44 = tmp38 * tmp43
    tmp46 = tmp44 * tmp45
    tmp48 = tmp46 + tmp47
    tmp49 = 20.0
    tmp50 = tmp48 > tmp49
    tmp51 = tl_math.exp(tmp48)
    tmp52 = libdevice.log1p(tmp51)
    tmp53 = tl.where(tmp50, tmp48, tmp52)
    tmp54 = libdevice.tanh(tmp53)
    tmp55 = tmp48 * tmp54
    tmp56 = tmp14 - tmp20
    tmp57 = (tmp25 / tmp39)
    tmp58 = tmp57 + tmp41
    tmp59 = libdevice.rsqrt(tmp58)
    tmp60 = tmp56 * tmp59
    tmp61 = tmp60 * tmp45
    tmp62 = tmp61 + tmp47
    tmp63 = tmp62 > tmp49
    tmp64 = tl_math.exp(tmp62)
    tmp65 = libdevice.log1p(tmp64)
    tmp66 = tl.where(tmp63, tmp62, tmp65)
    tmp67 = libdevice.tanh(tmp66)
    tmp68 = tmp62 * tmp67
    tmp69 = tmp26 - tmp32
    tmp70 = (tmp37 / tmp39)
    tmp71 = tmp70 + tmp41
    tmp72 = libdevice.rsqrt(tmp71)
    tmp73 = tmp69 * tmp72
    tmp74 = tmp73 * tmp45
    tmp75 = tmp74 + tmp47
    tmp76 = tmp75 > tmp49
    tmp77 = tl_math.exp(tmp75)
    tmp78 = libdevice.log1p(tmp77)
    tmp79 = tl.where(tmp76, tmp75, tmp78)
    tmp80 = libdevice.tanh(tmp79)
    tmp81 = tmp75 * tmp80
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp55, None)
    tl.store(in_out_ptr1 + (r0_1 + 512*x0), tmp68, None)
    tl.store(in_out_ptr2 + (r0_1 + 512*x0), tmp81, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/by/cbyo4oif3wgt6rfyhyi7kagfyyjevmvlimagcbmln6ctfugdtoub.py
# Topologically Sorted Source Nodes: [z_9], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   z_9 => cat_11
# Graph fragment:
#   %cat_11 : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_90, %tanh_42], -1), kwargs = {})
triton_poi_fused_cat_28 = async_compile.triton('triton_poi_fused_cat_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*i64', 'in_ptr5': '*i64', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 8, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_28(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4210688
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = (xindex % 514)
    x1 = xindex // 514
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 512, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (512*x1 + (((x0) % 512))), tmp4, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 514, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (4*x1 + ((-512) + x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.load(in_ptr2 + ((-512) + x0), tmp6, eviction_policy='evict_last', other=0.0)
    tmp11 = tmp9 + tmp10
    tmp12 = tl.load(in_ptr3 + (2*x1 + ((-512) + x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.load(in_ptr4 + (0))
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK])
    tmp15 = tl.where(tmp6, tmp14, 0)
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tl.load(in_ptr5 + (0))
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK])
    tmp19 = tl.where(tmp6, tmp18, 0)
    tmp20 = tmp19.to(tl.float32)
    tmp21 = 0.5
    tmp22 = tmp20 * tmp21
    tmp23 = tl.load(in_ptr1 + (2 + 4*x1 + ((-512) + x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp24 = tl.load(in_ptr2 + (2 + ((-512) + x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp25 = tmp23 + tmp24
    tmp26 = libdevice.tanh(tmp25)
    tmp27 = 1.0
    tmp28 = tmp26 + tmp27
    tmp29 = tmp22 * tmp28
    tmp30 = tmp16 + tmp29
    tmp31 = tl_math.exp(tmp30)
    tmp32 = tmp12 * tmp31
    tmp33 = tmp11 + tmp32
    tmp34 = libdevice.tanh(tmp33)
    tmp35 = tl.full(tmp34.shape, 0.0, tmp34.dtype)
    tmp36 = tl.where(tmp6, tmp34, tmp35)
    tmp37 = tl.where(tmp4, tmp5, tmp36)
    tl.store(out_ptr0 + (x2), tmp37, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/7d/c7dtoxbla6iwzmxzylrj4amzkuim7obq2h3lmuj55635qs3yekac.py
# Topologically Sorted Source Nodes: [layer_norm_37, input_48], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
# Source node to ATen node mapping:
#   input_48 => exp_47, gt_34, log1p_31, mul_152, tanh_43, where_35
#   layer_norm_37 => add_106, add_107, mul_150, mul_151, rsqrt_37, sub_75, var_mean_37
# Graph fragment:
#   %var_mean_37 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_108, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_75 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_108, %getitem_83), kwargs = {})
#   %add_106 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_82, 1e-05), kwargs = {})
#   %rsqrt_37 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_106,), kwargs = {})
#   %mul_150 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_75, %rsqrt_37), kwargs = {})
#   %mul_151 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_150, %view_109), kwargs = {})
#   %add_107 : [num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_151, %view_110), kwargs = {})
#   %gt_34 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%add_107, 20), kwargs = {})
#   %exp_47 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%add_107,), kwargs = {})
#   %log1p_31 : [num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp_47,), kwargs = {})
#   %where_35 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%gt_34, %add_107, %log1p_31), kwargs = {})
#   %tanh_43 : [num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%where_35,), kwargs = {})
#   %mul_152 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_107, %tanh_43), kwargs = {})
triton_red_fused_add_mish_mul_native_layer_norm_29 = async_compile.triton('triton_red_fused_add_mish_mul_native_layer_norm_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 65536, 'r0_': 512},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mish_mul_native_layer_norm_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 6, 'num_reduction': 2, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_red_fused_add_mish_mul_native_layer_norm_29(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 40960
    r0_numel = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 8192
    x3 = xindex
    tmp6_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_2 + 512*x1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_out_ptr0 + (r0_2 + 512*x3), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp1 = 1.0
        tmp2 = tmp0 * tmp1
        tmp4 = tmp2 + tmp3
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp6_mean_next, tmp6_m2_next, tmp6_weight_next = triton_helpers.welford_reduce(
            tmp5, tmp6_mean, tmp6_m2, tmp6_weight, roffset == 0
        )
        tmp6_mean = tl.where(r0_mask, tmp6_mean_next, tmp6_mean)
        tmp6_m2 = tl.where(r0_mask, tmp6_m2_next, tmp6_m2)
        tmp6_weight = tl.where(r0_mask, tmp6_weight_next, tmp6_weight)
    tmp9, tmp10, tmp11 = triton_helpers.welford(tmp6_mean, tmp6_m2, tmp6_weight, 1)
    tmp6 = tmp9[:, None]
    tmp7 = tmp10[:, None]
    tmp8 = tmp11[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp12 = tl.load(in_ptr0 + (r0_2 + 512*x1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp15 = tl.load(in_out_ptr0 + (r0_2 + 512*x3), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp24 = tl.load(in_ptr1 + (r0_2 + 512*x1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr2 + (r0_2 + 512*x1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp13 = 1.0
        tmp14 = tmp12 * tmp13
        tmp16 = tmp14 + tmp15
        tmp17 = tmp16 - tmp6
        tmp18 = 512.0
        tmp19 = (tmp7 / tmp18)
        tmp20 = 1e-05
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tmp28 = 20.0
        tmp29 = tmp27 > tmp28
        tmp30 = tl_math.exp(tmp27)
        tmp31 = libdevice.log1p(tmp30)
        tmp32 = tl.where(tmp29, tmp27, tmp31)
        tmp33 = libdevice.tanh(tmp32)
        tmp34 = tmp27 * tmp33
        tl.store(in_out_ptr0 + (r0_2 + 512*x3), tmp34, r0_mask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/fa/cfaut7d24n2pornerlr6qrzep24v3yw3zj3vx62xto2dcfbq3ctm.py
# Topologically Sorted Source Nodes: [x_58, dreg_bins_3, mul_38, x_59], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   dreg_bins_3 => add_112, convert_element_type_10, convert_element_type_9, iota_3, lt_3, mul_158, mul_159, sub_77, sub_78, where_37
#   mul_38 => mul_160
#   x_58 => div_13
#   x_59 => sum_22
# Graph fragment:
#   %_unsafe_index_tensor_5 : [num_users=2] = call_function[target=torch.ops.aten._unsafe_index.Tensor](args = (%view_124, [%slice_tensor_5]), kwargs = {})
#   %prepare_softmax_online_default_35 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%_unsafe_index_tensor_5, -1), kwargs = {})
#   %sub_tensor_36 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%_unsafe_index_tensor_5, %getitem_428), kwargs = {})
#   %exp_default_35 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_36,), kwargs = {})
#   %div_13 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_35, %getitem_429), kwargs = {})
#   %iota_3 : [num_users=3] = call_function[target=torch.ops.prims.iota.default](args = (101,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %lt_3 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%iota_3, 50.5), kwargs = {})
#   %convert_element_type_9 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%iota_3, torch.float32), kwargs = {})
#   %mul_158 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_9, 0.2), kwargs = {})
#   %add_112 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_158, -10), kwargs = {})
#   %sub_77 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (100, %iota_3), kwargs = {})
#   %convert_element_type_10 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sub_77, torch.float32), kwargs = {})
#   %mul_159 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_10, 0.2), kwargs = {})
#   %sub_78 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (10, %mul_159), kwargs = {})
#   %where_37 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_3, %add_112, %sub_78), kwargs = {})
#   %mul_160 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_13, %where_37), kwargs = {})
#   %sum_22 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_160, [-1], True), kwargs = {})
triton_red_fused__softmax_linspace_mul_sum_30 = async_compile.triton('triton_red_fused__softmax_linspace_mul_sum_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 16384, 'r0_': 128},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__softmax_linspace_mul_sum_30', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 1, 'num_reduction': 3, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_red_fused__softmax_linspace_mul_sum_30(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 16384
    r0_numel = 101
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 8192
    tmp0 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last')
    x0 = (xindex % 8192)
    _tmp11_max = tl.full([XBLOCK, R0_BLOCK], float('-inf'), tl.float32)
    _tmp11_sum = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp1 = tl.full([XBLOCK, R0_BLOCK], 5, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tmp5 = tl.load(in_ptr1 + (r0_2 + 101*tmp4), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp6 = 1.0
        tmp7 = tmp5 * tmp6
        tmp8 = tl.load(in_ptr2 + (r0_2 + 101*x0 + 827392*tmp4), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp9 = tmp7 + tmp8
        tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])

        _tmp11_max_next, _tmp11_sum_next = triton_helpers.online_softmax_combine(
            _tmp11_max, _tmp11_sum, tmp10, False
        )

        _tmp11_max = tl.where(r0_mask, _tmp11_max_next, _tmp11_max)
        _tmp11_sum = tl.where(r0_mask, _tmp11_sum_next, _tmp11_sum)

    tmp13, tmp14 = triton_helpers.online_softmax_reduce(
        _tmp11_max, _tmp11_sum, 1, False)
    tmp13 = tmp13[:, None]
    tmp14 = tmp14[:, None]
    tmp11 = tmp13
    tmp12 = tmp14
    _tmp43 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp15 = tl.full([XBLOCK, R0_BLOCK], 5, tl.int32)
        tmp16 = tmp0 + tmp15
        tmp17 = tmp0 < 0
        tmp18 = tl.where(tmp17, tmp16, tmp0)
        tmp19 = tl.load(in_ptr1 + (r0_2 + 101*tmp18), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp20 = 1.0
        tmp21 = tmp19 * tmp20
        tmp22 = tl.load(in_ptr2 + (r0_2 + 101*x0 + 827392*tmp18), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp23 = tmp21 + tmp22
        tmp24 = tmp23 - tmp11
        tmp25 = tl_math.exp(tmp24)
        tmp26 = (tmp25 / tmp12)
        tmp27 = r0_2
        tmp28 = tmp27.to(tl.float32)
        tmp29 = 50.5
        tmp30 = tmp28 < tmp29
        tmp31 = 0.2
        tmp32 = tmp28 * tmp31
        tmp33 = -10.0
        tmp34 = tmp32 + tmp33
        tmp35 = 100 + ((-1)*r0_2)
        tmp36 = tmp35.to(tl.float32)
        tmp37 = tmp36 * tmp31
        tmp38 = 10.0
        tmp39 = tmp38 - tmp37
        tmp40 = tl.where(tmp30, tmp34, tmp39)
        tmp41 = tmp26 * tmp40
        tmp42 = tl.broadcast_to(tmp41, [XBLOCK, R0_BLOCK])
        tmp44 = _tmp43 + tmp42
        _tmp43 = tl.where(r0_mask, tmp44, _tmp43)
    tmp43 = tl.sum(_tmp43, 1)[:, None]
    tl.store(in_out_ptr0 + (x3), tmp43, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/5a/c5aidi4qnjixyyo4wsazmcrr5ajgzwf3brmph6kvn7gj5i6nkvca.py
# Topologically Sorted Source Nodes: [x_22, dreg_bins, mul_19, x_23, sign, abs_1, exp_3, sub_12, mul_22, G, sigmoid, gt, add_17, termination_1, sub_15, mul_25, x_33, dreg_bins_1, mul_23, x_34, sign_1, abs_2, exp_4, sub_14, reward_1, mul_26, G_1, sigmoid_1, gt_1, float_2, add_19, termination_2, sub_17, mul_29, x_44, dreg_bins_2, mul_27, x_45, sign_2, abs_3, exp_5, sub_16, reward_2, mul_30, G_2, sigmoid_2, gt_2, float_3, add_21, termination_3, sub_22, mul_37, sign_3, abs_4, exp_7, sub_23, Q, sum_13, truediv_4, mul_40, value_22], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum, aten.sign, aten.abs, aten.exp, aten.sub, aten.add, aten.sigmoid, aten.gt, aten.clamp, aten.rsub, aten._to_copy, aten.div, aten.nan_to_num]
# Source node to ATen node mapping:
#   G => add_56
#   G_1 => add_73
#   G_2 => add_90
#   Q => mul_161
#   abs_1 => abs_1
#   abs_2 => abs_2
#   abs_3 => abs_3
#   abs_4 => abs_4
#   add_17 => convert_element_type_2
#   add_19 => add_78
#   add_21 => add_95
#   dreg_bins => add_49, convert_element_type, convert_element_type_1, iota, lt, mul_64, mul_65, sub_31, sub_32, where_14
#   dreg_bins_1 => add_66, convert_element_type_3, convert_element_type_4, iota_1, lt_1, mul_90, mul_91, sub_44, sub_45, where_21
#   dreg_bins_2 => add_83, convert_element_type_6, convert_element_type_7, iota_2, lt_2, mul_116, mul_117, sub_57, sub_58, where_28
#   exp_3 => exp_20
#   exp_4 => exp_29
#   exp_5 => exp_38
#   exp_7 => exp_50
#   float_2 => convert_element_type_5
#   float_3 => convert_element_type_8
#   gt => gt_17
#   gt_1 => gt_24
#   gt_2 => gt_31
#   mul_19 => mul_66
#   mul_22 => mul_67
#   mul_23 => mul_92
#   mul_25 => mul_102
#   mul_26 => mul_103
#   mul_27 => mul_118
#   mul_29 => mul_128
#   mul_30 => mul_129
#   mul_37 => mul_148
#   mul_40 => mul_162
#   reward_1 => mul_93
#   reward_2 => mul_119
#   sigmoid => sigmoid
#   sigmoid_1 => sigmoid_1
#   sigmoid_2 => sigmoid_2
#   sign => sign
#   sign_1 => sign_1
#   sign_2 => sign_2
#   sign_3 => sign_3
#   sub_12 => sub_34
#   sub_14 => sub_47
#   sub_15 => sub_52
#   sub_16 => sub_60
#   sub_17 => sub_65
#   sub_22 => sub_74
#   sub_23 => sub_80
#   sum_13 => sum_23
#   termination_1 => clamp_max_1
#   termination_2 => clamp_max_2
#   termination_3 => clamp_max_3
#   truediv_4 => div_14
#   value_22 => eq, eq_1, full_default_5, full_default_6, full_default_7, isnan, where_38, where_39, where_40
#   x_22 => div_6
#   x_23 => sum_11
#   x_33 => div_8
#   x_34 => sum_14
#   x_44 => div_10
#   x_45 => sum_17
# Graph fragment:
#   %prepare_softmax_online_default_38 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_42, -1), kwargs = {})
#   %sub_tensor_39 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_42, %getitem_434), kwargs = {})
#   %exp_default_38 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_39,), kwargs = {})
#   %div_6 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_38, %getitem_435), kwargs = {})
#   %iota : [num_users=3] = call_function[target=torch.ops.prims.iota.default](args = (101,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %lt : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%iota, 50.5), kwargs = {})
#   %convert_element_type : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%iota, torch.float32), kwargs = {})
#   %mul_64 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, 0.2), kwargs = {})
#   %add_49 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_64, -10), kwargs = {})
#   %sub_31 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (100, %iota), kwargs = {})
#   %convert_element_type_1 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sub_31, torch.float32), kwargs = {})
#   %mul_65 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_1, 0.2), kwargs = {})
#   %sub_32 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (10, %mul_65), kwargs = {})
#   %where_14 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt, %add_49, %sub_32), kwargs = {})
#   %mul_66 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_6, %where_14), kwargs = {})
#   %sum_11 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_66, [-1], True), kwargs = {})
#   %sign : [num_users=1] = call_function[target=torch.ops.aten.sign.default](args = (%sum_11,), kwargs = {})
#   %abs_1 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sum_11,), kwargs = {})
#   %exp_20 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%abs_1,), kwargs = {})
#   %sub_34 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%exp_20, 1), kwargs = {})
#   %mul_67 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sign, %sub_34), kwargs = {})
#   %add_56 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_67, 0), kwargs = {})
#   %sigmoid : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_56,), kwargs = {})
#   %gt_17 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%sigmoid, 0.5), kwargs = {})
#   %convert_element_type_2 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gt_17, torch.float32), kwargs = {})
#   %clamp_max_1 : [num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%convert_element_type_2, 1.0), kwargs = {})
#   %sub_52 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %clamp_max_1), kwargs = {})
#   %mul_102 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_52, 0.95), kwargs = {})
#   %prepare_softmax_online_default_37 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_62, -1), kwargs = {})
#   %sub_tensor_38 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_62, %getitem_432), kwargs = {})
#   %exp_default_37 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_38,), kwargs = {})
#   %div_8 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_37, %getitem_433), kwargs = {})
#   %iota_1 : [num_users=3] = call_function[target=torch.ops.prims.iota.default](args = (101,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %lt_1 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%iota_1, 50.5), kwargs = {})
#   %convert_element_type_3 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%iota_1, torch.float32), kwargs = {})
#   %mul_90 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_3, 0.2), kwargs = {})
#   %add_66 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_90, -10), kwargs = {})
#   %sub_44 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (100, %iota_1), kwargs = {})
#   %convert_element_type_4 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sub_44, torch.float32), kwargs = {})
#   %mul_91 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_4, 0.2), kwargs = {})
#   %sub_45 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (10, %mul_91), kwargs = {})
#   %where_21 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_1, %add_66, %sub_45), kwargs = {})
#   %mul_92 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_8, %where_21), kwargs = {})
#   %sum_14 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_92, [-1], True), kwargs = {})
#   %sign_1 : [num_users=1] = call_function[target=torch.ops.aten.sign.default](args = (%sum_14,), kwargs = {})
#   %abs_2 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sum_14,), kwargs = {})
#   %exp_29 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%abs_2,), kwargs = {})
#   %sub_47 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%exp_29, 1), kwargs = {})
#   %mul_93 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sign_1, %sub_47), kwargs = {})
#   %mul_103 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_102, %mul_93), kwargs = {})
#   %add_73 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_56, %mul_103), kwargs = {})
#   %sigmoid_1 : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_76,), kwargs = {})
#   %gt_24 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%sigmoid_1, 0.5), kwargs = {})
#   %convert_element_type_5 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gt_24, torch.float32), kwargs = {})
#   %add_78 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%clamp_max_1, %convert_element_type_5), kwargs = {})
#   %clamp_max_2 : [num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%add_78, 1.0), kwargs = {})
#   %sub_65 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %clamp_max_2), kwargs = {})
#   %mul_128 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_65, 0.9025), kwargs = {})
#   %prepare_softmax_online_default_36 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_82, -1), kwargs = {})
#   %sub_tensor_37 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_82, %getitem_430), kwargs = {})
#   %exp_default_36 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_37,), kwargs = {})
#   %div_10 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_36, %getitem_431), kwargs = {})
#   %iota_2 : [num_users=3] = call_function[target=torch.ops.prims.iota.default](args = (101,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %lt_2 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%iota_2, 50.5), kwargs = {})
#   %convert_element_type_6 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%iota_2, torch.float32), kwargs = {})
#   %mul_116 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_6, 0.2), kwargs = {})
#   %add_83 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_116, -10), kwargs = {})
#   %sub_57 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (100, %iota_2), kwargs = {})
#   %convert_element_type_7 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sub_57, torch.float32), kwargs = {})
#   %mul_117 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_7, 0.2), kwargs = {})
#   %sub_58 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (10, %mul_117), kwargs = {})
#   %where_28 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_2, %add_83, %sub_58), kwargs = {})
#   %mul_118 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_10, %where_28), kwargs = {})
#   %sum_17 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_118, [-1], True), kwargs = {})
#   %sign_2 : [num_users=1] = call_function[target=torch.ops.aten.sign.default](args = (%sum_17,), kwargs = {})
#   %abs_3 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sum_17,), kwargs = {})
#   %exp_38 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%abs_3,), kwargs = {})
#   %sub_60 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%exp_38, 1), kwargs = {})
#   %mul_119 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sign_2, %sub_60), kwargs = {})
#   %mul_129 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_128, %mul_119), kwargs = {})
#   %add_90 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_73, %mul_129), kwargs = {})
#   %sigmoid_2 : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_96,), kwargs = {})
#   %gt_31 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%sigmoid_2, 0.5), kwargs = {})
#   %convert_element_type_8 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gt_31, torch.float32), kwargs = {})
#   %add_95 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%clamp_max_2, %convert_element_type_8), kwargs = {})
#   %clamp_max_3 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%add_95, 1.0), kwargs = {})
#   %sub_74 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %clamp_max_3), kwargs = {})
#   %mul_148 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_74, 0.8573749999999999), kwargs = {})
#   %sign_3 : [num_users=1] = call_function[target=torch.ops.aten.sign.default](args = (%sum_22,), kwargs = {})
#   %abs_4 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sum_22,), kwargs = {})
#   %exp_50 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%abs_4,), kwargs = {})
#   %sub_80 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%exp_50, 1), kwargs = {})
#   %mul_161 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sign_3, %sub_80), kwargs = {})
#   %sum_23 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_161, [0]), kwargs = {})
#   %div_14 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_23, 2), kwargs = {})
#   %mul_162 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_148, %div_14), kwargs = {})
#   %eq_1 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%squeeze, inf), kwargs = {})
#   %full_default_7 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%squeeze, -inf), kwargs = {})
#   %full_default_6 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%squeeze,), kwargs = {})
#   %full_default_5 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_38 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan, %full_default_5, %squeeze), kwargs = {})
#   %where_39 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq, %full_default_6, %where_38), kwargs = {})
#   %where_40 : [num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%eq_1, %full_default_7, %where_39), kwargs = {})
triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_31 = async_compile.triton('triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_31', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr3': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_31', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr3'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 9, 'num_reduction': 15, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_31(in_out_ptr0, in_out_ptr3, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 8192
    r0_numel = 101
    R0_BLOCK: tl.constexpr = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 101*x0), r0_mask, other=0.0)
    tmp35 = tl.load(in_ptr1 + (r0_1 + 101*x0), r0_mask, other=0.0)
    tmp56 = tl.load(in_ptr2 + (r0_1 + 101*x0), r0_mask, other=0.0)
    tmp91 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp92 = tl.load(in_ptr4 + (0))
    tmp93 = tl.broadcast_to(tmp92, [XBLOCK, 1])
    tmp115 = tl.load(in_ptr5 + (x0), None, eviction_policy='evict_last')
    tmp137 = tl.load(in_out_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp147 = tl.load(in_ptr6 + (x0), None, eviction_policy='evict_last')
    tmp158 = tl.load(in_ptr6 + (8192 + x0), None, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask, tmp3, float("-inf"))
    tmp6 = triton_helpers.max2(tmp5, 1)[:, None]
    tmp7 = tmp1 - tmp6
    tmp8 = tl_math.exp(tmp7)
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None]
    tmp13 = tmp0 - tmp6
    tmp14 = tl_math.exp(tmp13)
    tmp15 = (tmp14 / tmp12)
    tmp16 = r0_1
    tmp17 = tmp16.to(tl.float32)
    tmp18 = 50.5
    tmp19 = tmp17 < tmp18
    tmp20 = 0.2
    tmp21 = tmp17 * tmp20
    tmp22 = -10.0
    tmp23 = tmp21 + tmp22
    tmp24 = 100 + ((-1)*r0_1)
    tmp25 = tmp24.to(tl.float32)
    tmp26 = tmp25 * tmp20
    tmp27 = 10.0
    tmp28 = tmp27 - tmp26
    tmp29 = tl.where(tmp19, tmp23, tmp28)
    tmp30 = tmp15 * tmp29
    tmp31 = tl.broadcast_to(tmp30, [XBLOCK, R0_BLOCK])
    tmp33 = tl.where(r0_mask, tmp31, 0)
    tmp34 = tl.sum(tmp33, 1)[:, None]
    tmp36 = tl.broadcast_to(tmp35, [XBLOCK, R0_BLOCK])
    tmp38 = tl.broadcast_to(tmp36, [XBLOCK, R0_BLOCK])
    tmp40 = tl.where(r0_mask, tmp38, float("-inf"))
    tmp41 = triton_helpers.max2(tmp40, 1)[:, None]
    tmp42 = tmp36 - tmp41
    tmp43 = tl_math.exp(tmp42)
    tmp44 = tl.broadcast_to(tmp43, [XBLOCK, R0_BLOCK])
    tmp46 = tl.where(r0_mask, tmp44, 0)
    tmp47 = tl.sum(tmp46, 1)[:, None]
    tmp48 = tmp35 - tmp41
    tmp49 = tl_math.exp(tmp48)
    tmp50 = (tmp49 / tmp47)
    tmp51 = tmp50 * tmp29
    tmp52 = tl.broadcast_to(tmp51, [XBLOCK, R0_BLOCK])
    tmp54 = tl.where(r0_mask, tmp52, 0)
    tmp55 = tl.sum(tmp54, 1)[:, None]
    tmp57 = tl.broadcast_to(tmp56, [XBLOCK, R0_BLOCK])
    tmp59 = tl.broadcast_to(tmp57, [XBLOCK, R0_BLOCK])
    tmp61 = tl.where(r0_mask, tmp59, float("-inf"))
    tmp62 = triton_helpers.max2(tmp61, 1)[:, None]
    tmp63 = tmp57 - tmp62
    tmp64 = tl_math.exp(tmp63)
    tmp65 = tl.broadcast_to(tmp64, [XBLOCK, R0_BLOCK])
    tmp67 = tl.where(r0_mask, tmp65, 0)
    tmp68 = tl.sum(tmp67, 1)[:, None]
    tmp69 = tmp56 - tmp62
    tmp70 = tl_math.exp(tmp69)
    tmp71 = (tmp70 / tmp68)
    tmp72 = tmp71 * tmp29
    tmp73 = tl.broadcast_to(tmp72, [XBLOCK, R0_BLOCK])
    tmp75 = tl.where(r0_mask, tmp73, 0)
    tmp76 = tl.sum(tmp75, 1)[:, None]
    tmp77 = tl.full([1, 1], 0, tl.int32)
    tmp78 = tmp77 < tmp34
    tmp79 = tmp78.to(tl.int8)
    tmp80 = tmp34 < tmp77
    tmp81 = tmp80.to(tl.int8)
    tmp82 = tmp79 - tmp81
    tmp83 = tmp82.to(tmp34.dtype)
    tmp84 = tl_math.abs(tmp34)
    tmp85 = tl_math.exp(tmp84)
    tmp86 = 1.0
    tmp87 = tmp85 - tmp86
    tmp88 = tmp83 * tmp87
    tmp89 = 0.0
    tmp90 = tmp88 + tmp89
    tmp94 = tmp91 + tmp93
    tmp95 = tl.sigmoid(tmp94)
    tmp96 = 0.5
    tmp97 = tmp95 > tmp96
    tmp98 = tmp97.to(tl.float32)
    tmp99 = triton_helpers.minimum(tmp98, tmp86)
    tmp100 = tmp86 - tmp99
    tmp101 = 0.95
    tmp102 = tmp100 * tmp101
    tmp103 = tmp77 < tmp55
    tmp104 = tmp103.to(tl.int8)
    tmp105 = tmp55 < tmp77
    tmp106 = tmp105.to(tl.int8)
    tmp107 = tmp104 - tmp106
    tmp108 = tmp107.to(tmp55.dtype)
    tmp109 = tl_math.abs(tmp55)
    tmp110 = tl_math.exp(tmp109)
    tmp111 = tmp110 - tmp86
    tmp112 = tmp108 * tmp111
    tmp113 = tmp102 * tmp112
    tmp114 = tmp90 + tmp113
    tmp116 = tmp115 + tmp93
    tmp117 = tl.sigmoid(tmp116)
    tmp118 = tmp117 > tmp96
    tmp119 = tmp118.to(tl.float32)
    tmp120 = tmp99 + tmp119
    tmp121 = triton_helpers.minimum(tmp120, tmp86)
    tmp122 = tmp86 - tmp121
    tmp123 = 0.9025
    tmp124 = tmp122 * tmp123
    tmp125 = tmp77 < tmp76
    tmp126 = tmp125.to(tl.int8)
    tmp127 = tmp76 < tmp77
    tmp128 = tmp127.to(tl.int8)
    tmp129 = tmp126 - tmp128
    tmp130 = tmp129.to(tmp76.dtype)
    tmp131 = tl_math.abs(tmp76)
    tmp132 = tl_math.exp(tmp131)
    tmp133 = tmp132 - tmp86
    tmp134 = tmp130 * tmp133
    tmp135 = tmp124 * tmp134
    tmp136 = tmp114 + tmp135
    tmp138 = tmp137 + tmp93
    tmp139 = tl.sigmoid(tmp138)
    tmp140 = tmp139 > tmp96
    tmp141 = tmp140.to(tl.float32)
    tmp142 = tmp121 + tmp141
    tmp143 = triton_helpers.minimum(tmp142, tmp86)
    tmp144 = tmp86 - tmp143
    tmp145 = 0.8573749999999999
    tmp146 = tmp144 * tmp145
    tmp148 = tmp77 < tmp147
    tmp149 = tmp148.to(tl.int8)
    tmp150 = tmp147 < tmp77
    tmp151 = tmp150.to(tl.int8)
    tmp152 = tmp149 - tmp151
    tmp153 = tmp152.to(tmp147.dtype)
    tmp154 = tl_math.abs(tmp147)
    tmp155 = tl_math.exp(tmp154)
    tmp156 = tmp155 - tmp86
    tmp157 = tmp153 * tmp156
    tmp159 = tmp77 < tmp158
    tmp160 = tmp159.to(tl.int8)
    tmp161 = tmp158 < tmp77
    tmp162 = tmp161.to(tl.int8)
    tmp163 = tmp160 - tmp162
    tmp164 = tmp163.to(tmp158.dtype)
    tmp165 = tl_math.abs(tmp158)
    tmp166 = tl_math.exp(tmp165)
    tmp167 = tmp166 - tmp86
    tmp168 = tmp164 * tmp167
    tmp169 = tmp157 + tmp168
    tmp170 = tmp169 * tmp96
    tmp171 = tmp146 * tmp170
    tmp172 = tmp136 + tmp171
    tmp173 = float("inf")
    tmp174 = tmp172 == tmp173
    tmp175 = float("-inf")
    tmp176 = tmp172 == tmp175
    tmp177 = libdevice.isnan(tmp172).to(tl.int1)
    tmp178 = tl.where(tmp177, tmp89, tmp172)
    tmp179 = -3.4028234663852886e+38
    tmp180 = tl.where(tmp176, tmp179, tmp178)
    tmp181 = 3.4028234663852886e+38
    tmp182 = tl.where(tmp174, tmp181, tmp180)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp182, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/qp/cqpmlzd55cvrbizcl45dlx46l7h6e2rp72n2wdxbb5ztus6jhr2h.py
# Topologically Sorted Source Nodes: [elite_value, amax, sub_24, mul_41, score, sum_14, sum_15], Original ATen: [aten.gather, aten.amax, aten.sub, aten.mul, aten.exp, aten.sum]
# Source node to ATen node mapping:
#   amax => amax_10
#   elite_value => gather
#   mul_41 => mul_163
#   score => exp_51
#   sub_24 => sub_81
#   sum_14 => sum_24
#   sum_15 => sum_25
# Graph fragment:
#   %gather : [num_users=2] = call_function[target=torch.ops.aten.gather.default](args = (%where_40, 1, %getitem_87), kwargs = {})
#   %amax_10 : [num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%gather, [1], True), kwargs = {})
#   %sub_81 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%gather, %amax_10), kwargs = {})
#   %mul_163 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_81, 0.5), kwargs = {})
#   %exp_51 : [num_users=2] = call_function[target=torch.ops.aten.exp.default](args = (%mul_163,), kwargs = {})
#   %sum_24 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%exp_51, [1], True), kwargs = {})
#   %sum_25 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%unsqueeze_9, [2]), kwargs = {})
triton_per_fused_amax_exp_gather_mul_sub_sum_32 = async_compile.triton('triton_per_fused_amax_exp_gather_mul_sub_sum_32', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_amax_exp_gather_mul_sub_sum_32', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 1, 'num_reduction': 3, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_amax_exp_gather_mul_sub_sum_32(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 16
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 64*x0), xmask, other=0.0)
    tmp1 = tl.full([XBLOCK, R0_BLOCK], 512, tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 512)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 512")
    tmp6 = tl.load(in_ptr1 + (tmp4 + 512*x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, float("-inf"))
    tmp10 = triton_helpers.max2(tmp9, 1)[:, None]
    tmp11 = tmp6 - tmp10
    tmp12 = 0.5
    tmp13 = tmp11 * tmp12
    tmp14 = tl_math.exp(tmp13)
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp17 = tl.where(xmask, tmp15, 0)
    tmp18 = tl.sum(tmp17, 1)[:, None]
    tmp19 = (tmp14 / tmp18)
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp10, xmask)
    tl.store(out_ptr1 + (x0), tmp18, xmask)
    tl.store(out_ptr2 + (x0), tmp23, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/rj/crjqo56qfjrui4kn5ufz2r23zw46j2a7ghmxsru4hdxtbaysgcly.py
# Topologically Sorted Source Nodes: [elite_actions, mul_42, sum_16, sub_25, pow_9, mul_43, sum_17], Original ATen: [aten.gather, aten.mul, aten.sum, aten.sub, aten.pow]
# Source node to ATen node mapping:
#   elite_actions => gather_1
#   mul_42 => mul_164
#   mul_43 => mul_165
#   pow_9 => pow_9
#   sub_25 => sub_82
#   sum_16 => sum_26
#   sum_17 => sum_27
# Graph fragment:
#   %gather_1 : [num_users=2] = call_function[target=torch.ops.aten.gather.default](args = (%cat_4, 2, %expand_8), kwargs = {})
#   %mul_164 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_9, %gather_1), kwargs = {})
#   %sum_26 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_164, [2]), kwargs = {})
#   %sub_82 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%gather_1, %unsqueeze_10), kwargs = {})
#   %pow_9 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_82, 2), kwargs = {})
#   %mul_165 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_9, %pow_9), kwargs = {})
#   %sum_27 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_165, [2]), kwargs = {})
triton_per_fused_gather_mul_pow_sub_sum_33 = async_compile.triton('triton_per_fused_gather_mul_pow_sub_sum_33', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_gather_mul_pow_sub_sum_33', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 4, 'num_reduction': 2, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_gather_mul_pow_sub_sum_33(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 96
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_3 = r0_index
    x1 = ((xindex // 2) % 16)
    x0 = (xindex % 2)
    x4 = xindex // 2
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_3 + 64*x1), xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([XBLOCK, R0_BLOCK], 512, tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 512)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 512")
    tmp6 = tl.load(in_ptr1 + (tmp4 + 512*x1), xmask, eviction_policy='evict_last')
    tmp8 = tmp6 - tmp7
    tmp9 = 0.5
    tmp10 = tmp8 * tmp9
    tmp11 = tl_math.exp(tmp10)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tl.load(in_ptr4 + (x0 + 2*tmp4 + 1024*x4), xmask)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None]
    tmp21 = 1e-09
    tmp22 = tmp20 + tmp21
    tmp23 = (tmp19 / tmp22)
    tmp24 = tmp14 - tmp23
    tmp25 = tmp24 * tmp24
    tmp26 = tmp13 * tmp25
    tmp27 = tl.broadcast_to(tmp26, [XBLOCK, R0_BLOCK])
    tmp29 = tl.where(xmask, tmp27, 0)
    tmp30 = tl.sum(tmp29, 1)[:, None]
    tl.store(out_ptr0 + (x5), tmp19, xmask)
    tl.store(out_ptr1 + (x5), tmp30, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/vt/cvtvbbus4jqtwjhgawbuxgsa4vzyfo3y3qlb3vq44nhby4ljn53j.py
# Topologically Sorted Source Nodes: [noise_1, mul_44, add_29, sample_1], Original ATen: [aten.randn, aten.mul, aten.add, aten.clamp]
# Source node to ATen node mapping:
#   add_29 => add_115
#   mul_44 => mul_166
#   noise_1 => inductor_lookup_seed_default_5, inductor_random_default_10
#   sample_1 => clamp_max_5, clamp_min_2
# Graph fragment:
#   %inductor_lookup_seed_default_5 : [num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 5), kwargs = {})
#   %inductor_random_default_10 : [num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([3, 16, 488, 2], %inductor_lookup_seed_default_5, randn), kwargs = {})
#   %mul_166 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_12, %inductor_random_default_10), kwargs = {})
#   %add_115 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_11, %mul_166), kwargs = {})
#   %clamp_min_2 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_115, -1), kwargs = {})
#   %clamp_max_5 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_2, 1), kwargs = {})
triton_poi_fused_add_clamp_mul_randn_34 = async_compile.triton('triton_poi_fused_add_clamp_mul_randn_34', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr1': '*fp32', 'load_seed_offset': 'i32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_mul_randn_34', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 3, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_mul_randn_34(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, load_seed_offset, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46848
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    x1 = (xindex % 2)
    x5 = xindex // 976
    x3 = ((xindex // 976) % 16)
    x6 = (xindex % 976)
    tmp3 = tl.load(in_ptr1 + (x1 + 2*x5), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x3), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr3 + (x1 + 2*x5), xmask, eviction_policy='evict_last')
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = x0
    tmp2 = tl.randn(tmp0, (tmp1).to(tl.uint32))
    tmp5 = 1e-09
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp3 / tmp6)
    tmp9 = (tmp8 / tmp6)
    tmp10 = libdevice.sqrt(tmp9)
    tmp11 = 0.05
    tmp12 = triton_helpers.maximum(tmp10, tmp11)
    tmp13 = 2.0
    tmp14 = triton_helpers.minimum(tmp12, tmp13)
    tmp15 = tmp14 * tmp2
    tmp16 = tmp7 + tmp15
    tmp17 = -1.0
    tmp18 = triton_helpers.maximum(tmp16, tmp17)
    tmp19 = 1.0
    tmp20 = triton_helpers.minimum(tmp18, tmp19)
    tl.store(out_ptr1 + (x6 + 1024*x5), tmp20, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/lz/clzsmm4gs2iz2v3cfldagjdbxwe56q24uw6t7wuvijqoydndp3dx.py
# Topologically Sorted Source Nodes: [x_222, dreg_bins_20, mul_149, x_223, sign_20, abs_21, exp_33, sub_82, mul_152, G_15, sigmoid_15, gt_15, add_87, termination_21, sub_85, mul_155, x_233, dreg_bins_21, mul_153, x_234, sign_21, abs_22, exp_34, sub_84, reward_16, mul_156, G_16, sigmoid_16, gt_16, float_17, add_89, termination_22, sub_87, mul_159, x_244, dreg_bins_22, mul_157, x_245, sign_22, abs_23, exp_35, sub_86, reward_17, mul_160, G_17, sigmoid_17, gt_17, float_18, add_91, termination_23, alive, mul_169, sign_23, abs_24, exp_37, sub_92, Q_5, sum_68, q, boot, value_92], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum, aten.sign, aten.abs, aten.exp, aten.sub, aten.add, aten.sigmoid, aten.gt, aten.clamp, aten.rsub, aten._to_copy, aten.div, aten.nan_to_num]
# Source node to ATen node mapping:
#   G_15 => add_411
#   G_16 => add_428
#   G_17 => add_445
#   Q_5 => mul_705
#   abs_21 => abs_21
#   abs_22 => abs_22
#   abs_23 => abs_23
#   abs_24 => abs_24
#   add_87 => convert_element_type_57
#   add_89 => add_433
#   add_91 => add_450
#   alive => sub_350
#   boot => mul_707
#   dreg_bins_20 => add_404, convert_element_type_55, convert_element_type_56, iota_20, lt_20, mul_609, mul_610, sub_301, sub_302, where_159
#   dreg_bins_21 => add_421, convert_element_type_58, convert_element_type_59, iota_21, lt_21, mul_635, mul_636, sub_314, sub_315, where_166
#   dreg_bins_22 => add_438, convert_element_type_61, convert_element_type_62, iota_22, lt_22, mul_661, mul_662, sub_327, sub_328, where_173
#   exp_33 => exp_195
#   exp_34 => exp_204
#   exp_35 => exp_213
#   exp_37 => exp_225
#   float_17 => convert_element_type_60
#   float_18 => convert_element_type_63
#   gt_15 => gt_142
#   gt_16 => gt_149
#   gt_17 => gt_156
#   mul_149 => mul_611
#   mul_152 => mul_612
#   mul_153 => mul_637
#   mul_155 => mul_647
#   mul_156 => mul_648
#   mul_157 => mul_663
#   mul_159 => mul_673
#   mul_160 => mul_674
#   mul_169 => mul_706
#   q => div_74
#   reward_16 => mul_638
#   reward_17 => mul_664
#   sigmoid_15 => sigmoid_15
#   sigmoid_16 => sigmoid_16
#   sigmoid_17 => sigmoid_17
#   sign_20 => sign_20
#   sign_21 => sign_21
#   sign_22 => sign_22
#   sign_23 => sign_23
#   sub_82 => sub_304
#   sub_84 => sub_317
#   sub_85 => sub_322
#   sub_86 => sub_330
#   sub_87 => sub_335
#   sub_92 => sub_349
#   sum_68 => sum_113
#   termination_21 => clamp_max_26
#   termination_22 => clamp_max_27
#   termination_23 => clamp_max_28
#   value_92 => eq_10, eq_11, full_default_30, full_default_31, full_default_32, isnan_5, where_183, where_184, where_185
#   x_222 => div_66
#   x_223 => sum_101
#   x_233 => div_68
#   x_234 => sum_104
#   x_244 => div_70
#   x_245 => sum_107
# Graph fragment:
#   %prepare_softmax_online_default_3 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_482, -1), kwargs = {})
#   %sub_tensor_4 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_482, %getitem_364), kwargs = {})
#   %exp_default_3 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_4,), kwargs = {})
#   %div_66 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_3, %getitem_365), kwargs = {})
#   %iota_20 : [num_users=3] = call_function[target=torch.ops.prims.iota.default](args = (101,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %lt_20 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%iota_20, 50.5), kwargs = {})
#   %convert_element_type_55 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%iota_20, torch.float32), kwargs = {})
#   %mul_609 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_55, 0.2), kwargs = {})
#   %add_404 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_609, -10), kwargs = {})
#   %sub_301 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (100, %iota_20), kwargs = {})
#   %convert_element_type_56 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sub_301, torch.float32), kwargs = {})
#   %mul_610 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_56, 0.2), kwargs = {})
#   %sub_302 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (10, %mul_610), kwargs = {})
#   %where_159 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_20, %add_404, %sub_302), kwargs = {})
#   %mul_611 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_66, %where_159), kwargs = {})
#   %sum_101 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_611, [-1], True), kwargs = {})
#   %sign_20 : [num_users=1] = call_function[target=torch.ops.aten.sign.default](args = (%sum_101,), kwargs = {})
#   %abs_21 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sum_101,), kwargs = {})
#   %exp_195 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%abs_21,), kwargs = {})
#   %sub_304 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%exp_195, 1), kwargs = {})
#   %mul_612 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sign_20, %sub_304), kwargs = {})
#   %add_411 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_612, 0), kwargs = {})
#   %sigmoid_15 : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_496,), kwargs = {})
#   %gt_142 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%sigmoid_15, 0.5), kwargs = {})
#   %convert_element_type_57 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gt_142, torch.float32), kwargs = {})
#   %clamp_max_26 : [num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%convert_element_type_57, 1.0), kwargs = {})
#   %sub_322 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %clamp_max_26), kwargs = {})
#   %mul_647 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_322, 0.95), kwargs = {})
#   %prepare_softmax_online_default_2 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_502, -1), kwargs = {})
#   %sub_tensor_3 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_502, %getitem_362), kwargs = {})
#   %exp_default_2 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_3,), kwargs = {})
#   %div_68 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_2, %getitem_363), kwargs = {})
#   %iota_21 : [num_users=3] = call_function[target=torch.ops.prims.iota.default](args = (101,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %lt_21 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%iota_21, 50.5), kwargs = {})
#   %convert_element_type_58 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%iota_21, torch.float32), kwargs = {})
#   %mul_635 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_58, 0.2), kwargs = {})
#   %add_421 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_635, -10), kwargs = {})
#   %sub_314 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (100, %iota_21), kwargs = {})
#   %convert_element_type_59 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sub_314, torch.float32), kwargs = {})
#   %mul_636 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_59, 0.2), kwargs = {})
#   %sub_315 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (10, %mul_636), kwargs = {})
#   %where_166 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_21, %add_421, %sub_315), kwargs = {})
#   %mul_637 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_68, %where_166), kwargs = {})
#   %sum_104 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_637, [-1], True), kwargs = {})
#   %sign_21 : [num_users=1] = call_function[target=torch.ops.aten.sign.default](args = (%sum_104,), kwargs = {})
#   %abs_22 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sum_104,), kwargs = {})
#   %exp_204 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%abs_22,), kwargs = {})
#   %sub_317 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%exp_204, 1), kwargs = {})
#   %mul_638 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sign_21, %sub_317), kwargs = {})
#   %mul_648 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_647, %mul_638), kwargs = {})
#   %add_428 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_411, %mul_648), kwargs = {})
#   %sigmoid_16 : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_516,), kwargs = {})
#   %gt_149 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%sigmoid_16, 0.5), kwargs = {})
#   %convert_element_type_60 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gt_149, torch.float32), kwargs = {})
#   %add_433 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%clamp_max_26, %convert_element_type_60), kwargs = {})
#   %clamp_max_27 : [num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%add_433, 1.0), kwargs = {})
#   %sub_335 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %clamp_max_27), kwargs = {})
#   %mul_673 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_335, 0.9025), kwargs = {})
#   %prepare_softmax_online_default_1 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_522, -1), kwargs = {})
#   %sub_tensor_2 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_522, %getitem_360), kwargs = {})
#   %exp_default_1 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_2,), kwargs = {})
#   %div_70 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_1, %getitem_361), kwargs = {})
#   %iota_22 : [num_users=3] = call_function[target=torch.ops.prims.iota.default](args = (101,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %lt_22 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%iota_22, 50.5), kwargs = {})
#   %convert_element_type_61 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%iota_22, torch.float32), kwargs = {})
#   %mul_661 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_61, 0.2), kwargs = {})
#   %add_438 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_661, -10), kwargs = {})
#   %sub_327 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (100, %iota_22), kwargs = {})
#   %convert_element_type_62 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sub_327, torch.float32), kwargs = {})
#   %mul_662 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_62, 0.2), kwargs = {})
#   %sub_328 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (10, %mul_662), kwargs = {})
#   %where_173 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_22, %add_438, %sub_328), kwargs = {})
#   %mul_663 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_70, %where_173), kwargs = {})
#   %sum_107 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_663, [-1], True), kwargs = {})
#   %sign_22 : [num_users=1] = call_function[target=torch.ops.aten.sign.default](args = (%sum_107,), kwargs = {})
#   %abs_23 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sum_107,), kwargs = {})
#   %exp_213 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%abs_23,), kwargs = {})
#   %sub_330 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%exp_213, 1), kwargs = {})
#   %mul_664 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sign_22, %sub_330), kwargs = {})
#   %mul_674 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_673, %mul_664), kwargs = {})
#   %add_445 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_428, %mul_674), kwargs = {})
#   %sigmoid_17 : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_536,), kwargs = {})
#   %gt_156 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%sigmoid_17, 0.5), kwargs = {})
#   %convert_element_type_63 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gt_156, torch.float32), kwargs = {})
#   %add_450 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%clamp_max_27, %convert_element_type_63), kwargs = {})
#   %clamp_max_28 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%add_450, 1.0), kwargs = {})
#   %sub_350 : [num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %clamp_max_28), kwargs = {})
#   %mul_706 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_350, 0.8573749999999999), kwargs = {})
#   %sign_23 : [num_users=1] = call_function[target=torch.ops.aten.sign.default](args = (%sum_112,), kwargs = {})
#   %abs_24 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sum_112,), kwargs = {})
#   %exp_225 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%abs_24,), kwargs = {})
#   %sub_349 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%exp_225, 1), kwargs = {})
#   %mul_705 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sign_23, %sub_349), kwargs = {})
#   %sum_113 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_705, [0]), kwargs = {})
#   %div_74 : [num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_113, 2), kwargs = {})
#   %mul_707 : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_706, %div_74), kwargs = {})
#   %eq_11 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%squeeze_5, inf), kwargs = {})
#   %full_default_32 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_10 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%squeeze_5, -inf), kwargs = {})
#   %full_default_31 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_5 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%squeeze_5,), kwargs = {})
#   %full_default_30 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_183 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_5, %full_default_30, %squeeze_5), kwargs = {})
#   %where_184 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_10, %full_default_31, %where_183), kwargs = {})
#   %where_185 : [num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%eq_11, %full_default_32, %where_184), kwargs = {})
triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_35 = async_compile.triton('triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'out_ptr3': '*fp32', 'out_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_35', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 9, 'num_reduction': 15, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_35(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr3, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 8192
    r0_numel = 101
    R0_BLOCK: tl.constexpr = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 101*x0), r0_mask, other=0.0)
    tmp35 = tl.load(in_ptr1 + (r0_1 + 101*x0), r0_mask, other=0.0)
    tmp56 = tl.load(in_ptr2 + (r0_1 + 101*x0), r0_mask, other=0.0)
    tmp91 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp92 = tl.load(in_ptr4 + (0))
    tmp93 = tl.broadcast_to(tmp92, [XBLOCK, 1])
    tmp115 = tl.load(in_ptr5 + (x0), None, eviction_policy='evict_last')
    tmp137 = tl.load(in_ptr6 + (x0), None, eviction_policy='evict_last')
    tmp147 = tl.load(in_ptr7 + (x0), None, eviction_policy='evict_last')
    tmp158 = tl.load(in_ptr7 + (8192 + x0), None, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask, tmp3, float("-inf"))
    tmp6 = triton_helpers.max2(tmp5, 1)[:, None]
    tmp7 = tmp1 - tmp6
    tmp8 = tl_math.exp(tmp7)
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None]
    tmp13 = tmp0 - tmp6
    tmp14 = tl_math.exp(tmp13)
    tmp15 = (tmp14 / tmp12)
    tmp16 = r0_1
    tmp17 = tmp16.to(tl.float32)
    tmp18 = 50.5
    tmp19 = tmp17 < tmp18
    tmp20 = 0.2
    tmp21 = tmp17 * tmp20
    tmp22 = -10.0
    tmp23 = tmp21 + tmp22
    tmp24 = 100 + ((-1)*r0_1)
    tmp25 = tmp24.to(tl.float32)
    tmp26 = tmp25 * tmp20
    tmp27 = 10.0
    tmp28 = tmp27 - tmp26
    tmp29 = tl.where(tmp19, tmp23, tmp28)
    tmp30 = tmp15 * tmp29
    tmp31 = tl.broadcast_to(tmp30, [XBLOCK, R0_BLOCK])
    tmp33 = tl.where(r0_mask, tmp31, 0)
    tmp34 = tl.sum(tmp33, 1)[:, None]
    tmp36 = tl.broadcast_to(tmp35, [XBLOCK, R0_BLOCK])
    tmp38 = tl.broadcast_to(tmp36, [XBLOCK, R0_BLOCK])
    tmp40 = tl.where(r0_mask, tmp38, float("-inf"))
    tmp41 = triton_helpers.max2(tmp40, 1)[:, None]
    tmp42 = tmp36 - tmp41
    tmp43 = tl_math.exp(tmp42)
    tmp44 = tl.broadcast_to(tmp43, [XBLOCK, R0_BLOCK])
    tmp46 = tl.where(r0_mask, tmp44, 0)
    tmp47 = tl.sum(tmp46, 1)[:, None]
    tmp48 = tmp35 - tmp41
    tmp49 = tl_math.exp(tmp48)
    tmp50 = (tmp49 / tmp47)
    tmp51 = tmp50 * tmp29
    tmp52 = tl.broadcast_to(tmp51, [XBLOCK, R0_BLOCK])
    tmp54 = tl.where(r0_mask, tmp52, 0)
    tmp55 = tl.sum(tmp54, 1)[:, None]
    tmp57 = tl.broadcast_to(tmp56, [XBLOCK, R0_BLOCK])
    tmp59 = tl.broadcast_to(tmp57, [XBLOCK, R0_BLOCK])
    tmp61 = tl.where(r0_mask, tmp59, float("-inf"))
    tmp62 = triton_helpers.max2(tmp61, 1)[:, None]
    tmp63 = tmp57 - tmp62
    tmp64 = tl_math.exp(tmp63)
    tmp65 = tl.broadcast_to(tmp64, [XBLOCK, R0_BLOCK])
    tmp67 = tl.where(r0_mask, tmp65, 0)
    tmp68 = tl.sum(tmp67, 1)[:, None]
    tmp69 = tmp56 - tmp62
    tmp70 = tl_math.exp(tmp69)
    tmp71 = (tmp70 / tmp68)
    tmp72 = tmp71 * tmp29
    tmp73 = tl.broadcast_to(tmp72, [XBLOCK, R0_BLOCK])
    tmp75 = tl.where(r0_mask, tmp73, 0)
    tmp76 = tl.sum(tmp75, 1)[:, None]
    tmp77 = tl.full([1, 1], 0, tl.int32)
    tmp78 = tmp77 < tmp34
    tmp79 = tmp78.to(tl.int8)
    tmp80 = tmp34 < tmp77
    tmp81 = tmp80.to(tl.int8)
    tmp82 = tmp79 - tmp81
    tmp83 = tmp82.to(tmp34.dtype)
    tmp84 = tl_math.abs(tmp34)
    tmp85 = tl_math.exp(tmp84)
    tmp86 = 1.0
    tmp87 = tmp85 - tmp86
    tmp88 = tmp83 * tmp87
    tmp89 = 0.0
    tmp90 = tmp88 + tmp89
    tmp94 = tmp91 + tmp93
    tmp95 = tl.sigmoid(tmp94)
    tmp96 = 0.5
    tmp97 = tmp95 > tmp96
    tmp98 = tmp97.to(tl.float32)
    tmp99 = triton_helpers.minimum(tmp98, tmp86)
    tmp100 = tmp86 - tmp99
    tmp101 = 0.95
    tmp102 = tmp100 * tmp101
    tmp103 = tmp77 < tmp55
    tmp104 = tmp103.to(tl.int8)
    tmp105 = tmp55 < tmp77
    tmp106 = tmp105.to(tl.int8)
    tmp107 = tmp104 - tmp106
    tmp108 = tmp107.to(tmp55.dtype)
    tmp109 = tl_math.abs(tmp55)
    tmp110 = tl_math.exp(tmp109)
    tmp111 = tmp110 - tmp86
    tmp112 = tmp108 * tmp111
    tmp113 = tmp102 * tmp112
    tmp114 = tmp90 + tmp113
    tmp116 = tmp115 + tmp93
    tmp117 = tl.sigmoid(tmp116)
    tmp118 = tmp117 > tmp96
    tmp119 = tmp118.to(tl.float32)
    tmp120 = tmp99 + tmp119
    tmp121 = triton_helpers.minimum(tmp120, tmp86)
    tmp122 = tmp86 - tmp121
    tmp123 = 0.9025
    tmp124 = tmp122 * tmp123
    tmp125 = tmp77 < tmp76
    tmp126 = tmp125.to(tl.int8)
    tmp127 = tmp76 < tmp77
    tmp128 = tmp127.to(tl.int8)
    tmp129 = tmp126 - tmp128
    tmp130 = tmp129.to(tmp76.dtype)
    tmp131 = tl_math.abs(tmp76)
    tmp132 = tl_math.exp(tmp131)
    tmp133 = tmp132 - tmp86
    tmp134 = tmp130 * tmp133
    tmp135 = tmp124 * tmp134
    tmp136 = tmp114 + tmp135
    tmp138 = tmp137 + tmp93
    tmp139 = tl.sigmoid(tmp138)
    tmp140 = tmp139 > tmp96
    tmp141 = tmp140.to(tl.float32)
    tmp142 = tmp121 + tmp141
    tmp143 = triton_helpers.minimum(tmp142, tmp86)
    tmp144 = tmp86 - tmp143
    tmp145 = 0.8573749999999999
    tmp146 = tmp144 * tmp145
    tmp148 = tmp77 < tmp147
    tmp149 = tmp148.to(tl.int8)
    tmp150 = tmp147 < tmp77
    tmp151 = tmp150.to(tl.int8)
    tmp152 = tmp149 - tmp151
    tmp153 = tmp152.to(tmp147.dtype)
    tmp154 = tl_math.abs(tmp147)
    tmp155 = tl_math.exp(tmp154)
    tmp156 = tmp155 - tmp86
    tmp157 = tmp153 * tmp156
    tmp159 = tmp77 < tmp158
    tmp160 = tmp159.to(tl.int8)
    tmp161 = tmp158 < tmp77
    tmp162 = tmp161.to(tl.int8)
    tmp163 = tmp160 - tmp162
    tmp164 = tmp163.to(tmp158.dtype)
    tmp165 = tl_math.abs(tmp158)
    tmp166 = tl_math.exp(tmp165)
    tmp167 = tmp166 - tmp86
    tmp168 = tmp164 * tmp167
    tmp169 = tmp157 + tmp168
    tmp170 = tmp169 * tmp96
    tmp171 = tmp146 * tmp170
    tmp172 = tmp136 + tmp171
    tmp173 = float("inf")
    tmp174 = tmp172 == tmp173
    tmp175 = float("-inf")
    tmp176 = tmp172 == tmp175
    tmp177 = libdevice.isnan(tmp172).to(tl.int1)
    tmp178 = tl.where(tmp177, tmp89, tmp172)
    tmp179 = -3.4028234663852886e+38
    tmp180 = tl.where(tmp176, tmp179, tmp178)
    tmp181 = 3.4028234663852886e+38
    tmp182 = tl.where(tmp174, tmp181, tmp180)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp136, None)
    tl.store(out_ptr3 + (x0), tmp171, None)
    tl.store(out_ptr4 + (x0), tmp182, None)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/pq/cpqyakulk7q3r6fupxyfm5xpyhkiwuh5g2rmw4hdvilvvosfjx6e.py
# Topologically Sorted Source Nodes: [elite_value_5, amax_5, sub_94, mul_171, score_10, sum_69, score_11, logits, exponential_, log_10, gumbels, add_99, y_soft, index_6, sum_70, components], Original ATen: [aten.gather, aten.amax, aten.sub, aten.mul, aten.exp, aten.sum, aten.div, aten.log, aten.exponential, aten.neg, aten.add, aten._softmax, aten.argmax, aten.stack]
# Source node to ATen node mapping:
#   add_99 => add_470
#   amax_5 => amax_50
#   components => cat_52
#   elite_value_5 => gather_10
#   exponential_ => full_default_33, ge, inductor_lookup_seed_default_15, inductor_random_default, log_10, mul_711, where_186
#   gumbels => neg_18
#   index_6 => argmax
#   log_10 => log_11
#   logits => log_9
#   mul_171 => mul_708
#   score_10 => exp_226
#   score_11 => div_75
#   sub_94 => sub_351
#   sum_69 => sum_114
#   sum_70 => sum_115
#   y_soft => div_79, exp_227, sum_118
# Graph fragment:
#   %gather_10 : [num_users=2] = call_function[target=torch.ops.aten.gather.default](args = (%where_185, 1, %getitem_357), kwargs = {})
#   %amax_50 : [num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%gather_10, [1], True), kwargs = {})
#   %sub_351 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%gather_10, %amax_50), kwargs = {})
#   %mul_708 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_351, 0.5), kwargs = {})
#   %exp_226 : [num_users=2] = call_function[target=torch.ops.aten.exp.default](args = (%mul_708,), kwargs = {})
#   %sum_114 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%exp_226, [1], True), kwargs = {})
#   %div_75 : [num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_226, %sum_114), kwargs = {})
#   %log_9 : [num_users=1] = call_function[target=torch.ops.aten.log.default](args = (%div_75,), kwargs = {})
#   %inductor_lookup_seed_default_15 : [num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 15), kwargs = {})
#   %inductor_random_default : [num_users=2] = call_function[target=torch.ops.prims.inductor_random.default](args = ([16, 64], %inductor_lookup_seed_default_15, rand), kwargs = {})
#   %ge : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%inductor_random_default, 0.9999999403953552), kwargs = {})
#   %full_default_33 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -5.960464477539063e-08), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %log_10 : [num_users=1] = call_function[target=torch.ops.aten.log.default](args = (%inductor_random_default,), kwargs = {})
#   %where_186 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ge, %full_default_33, %log_10), kwargs = {})
#   %mul_711 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_186, -1.0), kwargs = {})
#   %log_11 : [num_users=1] = call_function[target=torch.ops.aten.log.default](args = (%mul_711,), kwargs = {})
#   %neg_18 : [num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%log_11,), kwargs = {})
#   %add_470 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%log_9, %neg_18), kwargs = {})
#   %mul_tensor : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_470, 1), kwargs = {})
#   %amax_default : [num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%mul_tensor, [1], True), kwargs = {})
#   %sub_tensor : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_tensor, %amax_default), kwargs = {})
#   %div_tensor : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_tensor, 1.0), kwargs = {})
#   %exp_227 : [num_users=2] = call_function[target=torch.ops.aten.exp.default](args = (%div_tensor,), kwargs = {})
#   %sum_118 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%exp_227, [1], True), kwargs = {})
#   %div_79 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_227, %sum_118), kwargs = {})
#   %argmax : [num_users=2] = call_function[target=torch.ops.aten.argmax.default](args = (%div_79, -1), kwargs = {})
#   %sum_115 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%unsqueeze_44, [2]), kwargs = {})
#   %cat_52 : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_51, %unsqueeze_52, %unsqueeze_53, %unsqueeze_54, %unsqueeze_55], -1), kwargs = {})
triton_per_fused__softmax_add_amax_argmax_div_exp_exponential_gather_log_mul_neg_stack_sub_sum_36 = async_compile.triton('triton_per_fused__softmax_add_amax_argmax_div_exp_exponential_gather_log_mul_neg_stack_sub_sum_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*i64', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr5': '*i64', 'out_ptr6': '*fp32', 'out_ptr7': '*fp32', 'out_ptr8': '*fp32', 'out_ptr9': '*fp32', 'out_ptr10': '*fp32', 'load_seed_offset': 'i32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__softmax_add_amax_argmax_div_exp_exponential_gather_log_mul_neg_stack_sub_sum_36', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 2, 'num_reduction': 6, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused__softmax_add_amax_argmax_div_exp_exponential_gather_log_mul_neg_stack_sub_sum_36(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, out_ptr1, out_ptr2, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, out_ptr10, load_seed_offset, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 16
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 64*x0), xmask, other=0.0)
    tmp71 = tl.load(in_ptr6 + (0))
    tmp72 = tl.broadcast_to(tmp71, [XBLOCK, 1])
    tmp1 = tl.full([XBLOCK, R0_BLOCK], 512, tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 512)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 512")
    tmp6 = tl.load(in_ptr1 + (tmp4 + 512*x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, float("-inf"))
    tmp10 = triton_helpers.max2(tmp9, 1)[:, None]
    tmp11 = tmp6 - tmp10
    tmp12 = 0.5
    tmp13 = tmp11 * tmp12
    tmp14 = tl_math.exp(tmp13)
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp17 = tl.where(xmask, tmp15, 0)
    tmp18 = tl.sum(tmp17, 1)[:, None]
    tmp19 = (tmp14 / tmp18)
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None]
    tmp24 = tl.load(in_ptr2 + load_seed_offset)
    tmp25 = r0_1 + 64*x0
    tmp26 = tl.rand(tmp24, (tmp25).to(tl.uint32))
    tmp27 = tl_math.log(tmp19)
    tmp28 = 0.9999999403953552
    tmp29 = tmp26 >= tmp28
    tmp30 = tl_math.log(tmp26)
    tmp31 = -5.960464477539063e-08
    tmp32 = tl.where(tmp29, tmp31, tmp30)
    tmp33 = -1.0
    tmp34 = tmp32 * tmp33
    tmp35 = tl_math.log(tmp34)
    tmp36 = -tmp35
    tmp37 = tmp27 + tmp36
    tmp38 = 1.0
    tmp39 = tmp37 * tmp38
    tmp40 = tl.broadcast_to(tmp39, [XBLOCK, R0_BLOCK])
    tmp42 = tl.where(xmask, tmp40, float("-inf"))
    tmp43 = triton_helpers.max2(tmp42, 1)[:, None]
    tmp44 = tmp39 - tmp43
    tmp45 = tmp44 * tmp38
    tmp46 = tl_math.exp(tmp45)
    tmp47 = tl.broadcast_to(tmp46, [XBLOCK, R0_BLOCK])
    tmp49 = tl.where(xmask, tmp47, 0)
    tmp50 = tl.sum(tmp49, 1)[:, None]
    tmp51 = (tmp46 / tmp50)
    tmp52 = tl.broadcast_to(tmp51, [XBLOCK, R0_BLOCK])
    tmp54 = tl.where(xmask, tmp52, float("-inf"))
    tmp55 = tl.broadcast_to(rindex, tmp54.shape)
    tmp53_val, tmp53_idx = triton_helpers.max_with_index(tmp54, tmp55, 1)
    tmp53 = tmp53_idx[:, None]
    tmp56 = tl.full([XBLOCK, 1], 64, tl.int32)
    tmp57 = tmp53 + tmp56
    tmp58 = tmp53 < 0
    tmp59 = tl.where(tmp58, tmp57, tmp53)
    tl.device_assert(((0 <= tmp59) & (tmp59 < 64)) | ~(xmask), "index out of bounds: 0 <= tmp59 < 64")
    tmp61 = tl.load(in_ptr0 + (tmp59 + 64*x0), xmask, eviction_policy='evict_last')
    tmp62 = tl.full([XBLOCK, 1], 512, tl.int32)
    tmp63 = tmp61 + tmp62
    tmp64 = tmp61 < 0
    tmp65 = tl.where(tmp64, tmp63, tmp61)
    tl.device_assert(((0 <= tmp65) & (tmp65 < 512)) | ~(xmask), "index out of bounds: 0 <= tmp65 < 512")
    tmp67 = tl.load(in_ptr3 + (tmp65 + 512*x0), xmask, eviction_policy='evict_last')
    tmp68 = tl.load(in_ptr4 + (tmp65 + 512*x0), xmask, eviction_policy='evict_last')
    tmp69 = tmp67 + tmp68
    tmp70 = tl.load(in_ptr5 + (tmp65 + 512*x0), xmask, eviction_policy='evict_last')
    tmp73 = tmp70 + tmp72
    tmp74 = tl.sigmoid(tmp73)
    tmp75 = tmp74 > tmp12
    tmp76 = tmp75.to(tl.float32)
    tmp77 = triton_helpers.minimum(tmp76, tmp38)
    tmp78 = tl.load(in_ptr7 + (tmp65 + 512*x0), xmask, eviction_policy='evict_last')
    tmp79 = tmp78 + tmp72
    tmp80 = tl.sigmoid(tmp79)
    tmp81 = tmp80 > tmp12
    tmp82 = tmp81.to(tl.float32)
    tmp83 = tmp77 + tmp82
    tmp84 = triton_helpers.minimum(tmp83, tmp38)
    tmp85 = tl.load(in_ptr8 + (tmp65 + 512*x0), xmask, eviction_policy='evict_last')
    tmp86 = tmp85 + tmp72
    tmp87 = tl.sigmoid(tmp86)
    tmp88 = tmp87 > tmp12
    tmp89 = tmp88.to(tl.float32)
    tmp90 = tmp84 + tmp89
    tmp91 = triton_helpers.minimum(tmp90, tmp38)
    tmp92 = tmp38 - tmp91
    tmp93 = tl.load(in_ptr9 + (tmp65 + 512*x0), xmask, eviction_policy='evict_last')
    tmp94 = tl.full([1, 1], 0, tl.int32)
    tmp95 = tmp94 < tmp93
    tmp96 = tmp95.to(tl.int8)
    tmp97 = tmp93 < tmp94
    tmp98 = tmp97.to(tl.int8)
    tmp99 = tmp96 - tmp98
    tmp100 = tmp99.to(tmp93.dtype)
    tmp101 = tl_math.abs(tmp93)
    tmp102 = tl_math.exp(tmp101)
    tmp103 = tmp102 - tmp38
    tmp104 = tmp100 * tmp103
    tmp105 = tl.load(in_ptr9 + (8192 + tmp65 + 512*x0), xmask, eviction_policy='evict_last')
    tmp106 = tmp94 < tmp105
    tmp107 = tmp106.to(tl.int8)
    tmp108 = tmp105 < tmp94
    tmp109 = tmp108.to(tl.int8)
    tmp110 = tmp107 - tmp109
    tmp111 = tmp110.to(tmp105.dtype)
    tmp112 = tl_math.abs(tmp105)
    tmp113 = tl_math.exp(tmp112)
    tmp114 = tmp113 - tmp38
    tmp115 = tmp111 * tmp114
    tmp116 = tmp104 + tmp115
    tmp117 = tmp116 * tmp12
    tl.store(out_ptr6 + (5*x0), tmp67, xmask)
    tl.store(out_ptr7 + (5*x0), tmp68, xmask)
    tl.store(out_ptr8 + (5*x0), tmp69, xmask)
    tl.store(out_ptr9 + (5*x0), tmp92, xmask)
    tl.store(out_ptr10 + (5*x0), tmp117, xmask)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
    tl.store(out_ptr1 + (x0), tmp18, xmask)
    tl.store(out_ptr2 + (x0), tmp23, xmask)
    tl.store(out_ptr5 + (x0), tmp53, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/hr/chrg26g7wcjrhapgp3lqxnt43qumev5sugfx562pftinsvcheeng.py
# Topologically Sorted Source Nodes: [elite_actions_5, mul_172, sum_71, normalizer_5, mean_16, gather_14], Original ATen: [aten.gather, aten.mul, aten.sum, aten.add, aten.div]
# Source node to ATen node mapping:
#   elite_actions_5 => gather_11
#   gather_14 => gather_14
#   mean_16 => div_76
#   mul_172 => mul_709
#   normalizer_5 => add_469
#   sum_71 => sum_116
# Graph fragment:
#   %gather_11 : [num_users=2] = call_function[target=torch.ops.aten.gather.default](args = (%cat_44, 2, %expand_43), kwargs = {})
#   %mul_709 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_44, %gather_11), kwargs = {})
#   %sum_116 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_709, [2]), kwargs = {})
#   %add_469 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_115, 1e-09), kwargs = {})
#   %div_76 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_116, %add_469), kwargs = {})
#   %gather_14 : [num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%cat_44, 2, %expand_45), kwargs = {})
triton_per_fused_add_div_gather_mul_sum_37 = async_compile.triton('triton_per_fused_add_div_gather_mul_sum_37', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*i64', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_div_gather_mul_sum_37', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 5, 'num_reduction': 1, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False}
)
@triton.jit
def triton_per_fused_add_div_gather_mul_sum_37(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 96
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_3 = r0_index
    x1 = ((xindex // 2) % 16)
    x0 = (xindex % 2)
    x4 = xindex // 2
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_3 + 64*x1), xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr6 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([XBLOCK, R0_BLOCK], 512, tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 512)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 512")
    tmp6 = tl.load(in_ptr1 + (tmp4 + 512*x1), xmask, eviction_policy='evict_last')
    tmp8 = tmp6 - tmp7
    tmp9 = 0.5
    tmp10 = tmp8 * tmp9
    tmp11 = tl_math.exp(tmp10)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tl.load(in_ptr4 + (x0 + 2*tmp4 + 1024*x4), xmask)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None]
    tmp21 = tl.full([XBLOCK, 1], 64, tl.int32)
    tmp22 = tmp20 + tmp21
    tmp23 = tmp20 < 0
    tmp24 = tl.where(tmp23, tmp22, tmp20)
    tl.device_assert(((0 <= tmp24) & (tmp24 < 64)) | ~(xmask), "index out of bounds: 0 <= tmp24 < 64")
    tmp26 = tl.load(in_ptr0 + (tmp24 + 64*x1), xmask, eviction_policy='evict_last')
    tmp27 = tl.full([XBLOCK, 1], 512, tl.int32)
    tmp28 = tmp26 + tmp27
    tmp29 = tmp26 < 0
    tmp30 = tl.where(tmp29, tmp28, tmp26)
    tl.device_assert(((0 <= tmp30) & (tmp30 < 512)) | ~(xmask), "index out of bounds: 0 <= tmp30 < 512")
    tmp32 = tl.load(in_ptr4 + (x0 + 2*tmp30 + 1024*x4), xmask)
    tmp34 = 1e-09
    tmp35 = tmp33 + tmp34
    tmp36 = (tmp19 / tmp35)
    tl.store(out_ptr0 + (x5), tmp32, xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x5), tmp36, xmask)
''', device_str='cuda')


# kernel path: /home/liangshuang/tdmpc2/experiments/pufferdrive/diagnostics_tdmpc2_10m/compiler-cache/lw/clwyckqz5dfcz2m6wneq75irwladxk5yuu6gxeipfsa4tofkv34m.py
# Topologically Sorted Source Nodes: [clamp_12], Original ATen: [aten.clamp]
# Source node to ATen node mapping:
#   clamp_12 => clamp_max_30, clamp_min_12
# Graph fragment:
#   %clamp_min_12 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%squeeze_6, -1), kwargs = {})
#   %clamp_max_30 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_12, 1), kwargs = {})
triton_poi_fused_clamp_38 = async_compile.triton('triton_poi_fused_clamp_38', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=188, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_clamp_38', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '521ADE5958B7D85691853587C3BFF053B7D903BABA51246A58177490EECFCE4B', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clamp_38(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 2
    x0 = (xindex % 2)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([XBLOCK], 64, tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 64)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 64")
    tmp6 = tl.load(in_ptr1 + (tmp4 + 64*x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.full([XBLOCK], 512, tl.int32)
    tmp8 = tmp6 + tmp7
    tmp9 = tmp6 < 0
    tmp10 = tl.where(tmp9, tmp8, tmp6)
    tl.device_assert(((0 <= tmp10) & (tmp10 < 512)) | ~(xmask), "index out of bounds: 0 <= tmp10 < 512")
    tmp12 = tl.load(in_ptr2 + (x0 + 2*tmp10 + 1024*x1), xmask)
    tmp13 = -1.0
    tmp14 = triton_helpers.maximum(tmp12, tmp13)
    tmp15 = 1.0
    tmp16 = triton_helpers.minimum(tmp14, tmp15)
    tl.store(out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1 = args
    args.clear()
    assert_size_stride(arg0_1, (16, 1121), (1121, 1))
    assert_size_stride(arg1_1, (256, 1121), (1121, 1))
    assert_size_stride(arg2_1, (256, ), (1, ))
    assert_size_stride(arg3_1, (256, ), (1, ))
    assert_size_stride(arg4_1, (256, ), (1, ))
    assert_size_stride(arg5_1, (512, 256), (256, 1))
    assert_size_stride(arg6_1, (512, ), (1, ))
    assert_size_stride(arg7_1, (512, ), (1, ))
    assert_size_stride(arg8_1, (512, ), (1, ))
    assert_size_stride(arg9_1, (512, 512), (512, 1))
    assert_size_stride(arg10_1, (512, ), (1, ))
    assert_size_stride(arg11_1, (512, ), (1, ))
    assert_size_stride(arg12_1, (512, ), (1, ))
    assert_size_stride(arg13_1, (512, 512), (512, 1))
    assert_size_stride(arg14_1, (512, ), (1, ))
    assert_size_stride(arg15_1, (512, ), (1, ))
    assert_size_stride(arg16_1, (512, ), (1, ))
    assert_size_stride(arg17_1, (4, 512), (512, 1))
    assert_size_stride(arg18_1, (4, ), (1, ))
    assert_size_stride(arg19_1, (), ())
    assert_size_stride(arg20_1, (), ())
    assert_size_stride(arg21_1, (512, 514), (514, 1))
    assert_size_stride(arg22_1, (512, ), (1, ))
    assert_size_stride(arg23_1, (512, ), (1, ))
    assert_size_stride(arg24_1, (512, ), (1, ))
    assert_size_stride(arg25_1, (512, 512), (512, 1))
    assert_size_stride(arg26_1, (512, ), (1, ))
    assert_size_stride(arg27_1, (512, ), (1, ))
    assert_size_stride(arg28_1, (512, ), (1, ))
    assert_size_stride(arg29_1, (512, 512), (512, 1))
    assert_size_stride(arg30_1, (512, ), (1, ))
    assert_size_stride(arg31_1, (512, ), (1, ))
    assert_size_stride(arg32_1, (512, ), (1, ))
    assert_size_stride(arg33_1, (3, 16, 2), (32, 2, 1))
    assert_size_stride(arg34_1, (16, ), (1, ))
    assert_size_stride(arg35_1, (512, 514), (514, 1))
    assert_size_stride(arg36_1, (512, ), (1, ))
    assert_size_stride(arg37_1, (512, ), (1, ))
    assert_size_stride(arg38_1, (512, ), (1, ))
    assert_size_stride(arg39_1, (512, 512), (512, 1))
    assert_size_stride(arg40_1, (512, ), (1, ))
    assert_size_stride(arg41_1, (512, ), (1, ))
    assert_size_stride(arg42_1, (512, ), (1, ))
    assert_size_stride(arg43_1, (101, 512), (512, 1))
    assert_size_stride(arg44_1, (101, ), (1, ))
    assert_size_stride(arg45_1, (512, 512), (512, 1))
    assert_size_stride(arg46_1, (512, ), (1, ))
    assert_size_stride(arg47_1, (512, ), (1, ))
    assert_size_stride(arg48_1, (512, ), (1, ))
    assert_size_stride(arg49_1, (512, 512), (512, 1))
    assert_size_stride(arg50_1, (512, ), (1, ))
    assert_size_stride(arg51_1, (512, ), (1, ))
    assert_size_stride(arg52_1, (512, ), (1, ))
    assert_size_stride(arg53_1, (1, 512), (512, 1))
    assert_size_stride(arg54_1, (1, ), (1, ))
    assert_size_stride(arg55_1, (5, 512, 514), (263168, 514, 1))
    assert_size_stride(arg56_1, (5, 512), (512, 1))
    assert_size_stride(arg57_1, (5, 512), (512, 1))
    assert_size_stride(arg58_1, (5, 512), (512, 1))
    assert_size_stride(arg59_1, (5, 512, 512), (262144, 512, 1))
    assert_size_stride(arg60_1, (5, 512), (512, 1))
    assert_size_stride(arg61_1, (5, 512), (512, 1))
    assert_size_stride(arg62_1, (5, 512), (512, 1))
    assert_size_stride(arg63_1, (5, 101, 512), (51712, 512, 1))
    assert_size_stride(arg64_1, (5, 101), (101, 1))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf0 = empty_strided_cuda((16, 256), (256, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg2_1, arg0_1, reinterpret_tensor(arg1_1, (1121, 256), (1, 1121), 0), alpha=1, beta=1, out=buf0)
        del arg0_1
        del arg1_1
        del arg2_1
        buf27 = empty_strided_cuda((16, ), (1, ), torch.int64)
        # Topologically Sorted Source Nodes: [], Original ATen: []
        aten.randint.low_out(-9223372036854775808, 9223372036854775807, [16], out=buf27)
        buf110 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        buf156 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_20, x_31], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_0.run(arg35_1, buf110, buf156, 264192, stream=stream0)
        buf123 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        buf169 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_24, x_35], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_0.run(arg21_1, buf123, buf169, 264192, stream=stream0)
        buf202 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_42], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_1.run(arg35_1, buf202, 264192, stream=stream0)
        buf215 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_46], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_1.run(arg21_1, buf215, 264192, stream=stream0)
        # Topologically Sorted Source Nodes: [], Original ATen: []
        buf302 = torch.ops.aten.randperm.default(5, device=device(type='cuda', index=0), pin_memory=False)
        buf323 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        buf369 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_60, x_71], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_0.run(arg35_1, buf323, buf369, 264192, stream=stream0)
        buf336 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        buf382 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_64, x_75], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_0.run(arg21_1, buf336, buf382, 264192, stream=stream0)
        buf415 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_82], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_1.run(arg35_1, buf415, 264192, stream=stream0)
        buf428 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_86], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_1.run(arg21_1, buf428, 264192, stream=stream0)
        # Topologically Sorted Source Nodes: [], Original ATen: []
        buf515 = torch.ops.aten.randperm.default(5, device=device(type='cuda', index=0), pin_memory=False)
        buf536 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        buf582 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_100, x_111], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_0.run(arg35_1, buf536, buf582, 264192, stream=stream0)
        buf549 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        buf595 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_104, x_115], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_0.run(arg21_1, buf549, buf595, 264192, stream=stream0)
        buf628 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_122], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_1.run(arg35_1, buf628, 264192, stream=stream0)
        buf641 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_126], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_1.run(arg21_1, buf641, 264192, stream=stream0)
        # Topologically Sorted Source Nodes: [], Original ATen: []
        buf728 = torch.ops.aten.randperm.default(5, device=device(type='cuda', index=0), pin_memory=False)
        buf749 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        buf795 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_140, x_151], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_0.run(arg35_1, buf749, buf795, 264192, stream=stream0)
        buf762 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        buf808 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_144, x_155], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_0.run(arg21_1, buf762, buf808, 264192, stream=stream0)
        buf841 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_162], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_1.run(arg35_1, buf841, 264192, stream=stream0)
        buf854 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_166], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_1.run(arg21_1, buf854, 264192, stream=stream0)
        # Topologically Sorted Source Nodes: [], Original ATen: []
        buf941 = torch.ops.aten.randperm.default(5, device=device(type='cuda', index=0), pin_memory=False)
        buf962 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        buf1008 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_180, x_191], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_0.run(arg35_1, buf962, buf1008, 264192, stream=stream0)
        buf975 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        buf1021 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_184, x_195], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_0.run(arg21_1, buf975, buf1021, 264192, stream=stream0)
        buf1054 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_202], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_1.run(arg35_1, buf1054, 264192, stream=stream0)
        buf1067 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_206], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_1.run(arg21_1, buf1067, 264192, stream=stream0)
        # Topologically Sorted Source Nodes: [], Original ATen: []
        buf1154 = torch.ops.aten.randperm.default(5, device=device(type='cuda', index=0), pin_memory=False)
        buf1175 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        buf1221 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_220, x_231], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_0.run(arg35_1, buf1175, buf1221, 264192, stream=stream0)
        buf1188 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        buf1234 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_224, x_235], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_0.run(arg21_1, buf1188, buf1234, 264192, stream=stream0)
        buf1267 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_242], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_1.run(arg35_1, buf1267, 264192, stream=stream0)
        del arg35_1
        buf1280 = empty_strided_cuda((516, 512), (1, 516), torch.float32)
        # Topologically Sorted Source Nodes: [x_246], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_1.run(arg21_1, buf1280, 264192, stream=stream0)
        # Topologically Sorted Source Nodes: [], Original ATen: []
        buf1367 = torch.ops.aten.randperm.default(5, device=device(type='cuda', index=0), pin_memory=False)
        buf4 = buf0; del buf0  # reuse
        buf5 = buf4; del buf4  # reuse
        # Topologically Sorted Source Nodes: [layer_norm, input_1], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_2.run(buf5, arg3_1, arg4_1, 16, 256, stream=stream0)
        del arg3_1
        del arg4_1
        buf104 = empty_strided_cuda((16, 24, 2), (48, 2, 1), torch.float32)
        # Topologically Sorted Source Nodes: [eps_2], Original ATen: [aten.randn_like]
        stream0 = get_raw_stream(0)
        triton_poi_fused_randn_like_3.run(buf27, buf104, 2, 768, stream=stream0)
        buf106 = empty_strided_cuda((3, 16, 488, 2), (15616, 976, 2, 1), torch.float32)
        # Topologically Sorted Source Nodes: [noise], Original ATen: [aten.randn]
        stream0 = get_raw_stream(0)
        triton_poi_fused_randn_4.run(buf27, buf106, 3, 46848, stream=stream0)
        buf259 = empty_strided_cuda((16, 512, 2), (1024, 2, 1), torch.float32)
        # Topologically Sorted Source Nodes: [eps_3], Original ATen: [aten.randn_like]
        stream0 = get_raw_stream(0)
        triton_poi_fused_randn_like_5.run(buf27, buf259, 4, 16384, stream=stream0)
        buf472 = empty_strided_cuda((16, 512, 2), (1024, 2, 1), torch.float32)
        # Topologically Sorted Source Nodes: [eps_4], Original ATen: [aten.randn_like]
        stream0 = get_raw_stream(0)
        triton_poi_fused_randn_like_5.run(buf27, buf472, 6, 16384, stream=stream0)
        buf685 = empty_strided_cuda((16, 512, 2), (1024, 2, 1), torch.float32)
        # Topologically Sorted Source Nodes: [eps_5], Original ATen: [aten.randn_like]
        stream0 = get_raw_stream(0)
        triton_poi_fused_randn_like_5.run(buf27, buf685, 8, 16384, stream=stream0)
        buf898 = empty_strided_cuda((16, 512, 2), (1024, 2, 1), torch.float32)
        # Topologically Sorted Source Nodes: [eps_6], Original ATen: [aten.randn_like]
        stream0 = get_raw_stream(0)
        triton_poi_fused_randn_like_5.run(buf27, buf898, 10, 16384, stream=stream0)
        buf1111 = empty_strided_cuda((16, 512, 2), (1024, 2, 1), torch.float32)
        # Topologically Sorted Source Nodes: [eps_7], Original ATen: [aten.randn_like]
        stream0 = get_raw_stream(0)
        triton_poi_fused_randn_like_5.run(buf27, buf1111, 12, 16384, stream=stream0)
        buf1324 = empty_strided_cuda((16, 512, 2), (1024, 2, 1), torch.float32)
        # Topologically Sorted Source Nodes: [eps_8], Original ATen: [aten.randn_like]
        stream0 = get_raw_stream(0)
        triton_poi_fused_randn_like_5.run(buf27, buf1324, 14, 16384, stream=stream0)
        buf303 = buf302
        assert_size_stride(buf303, (5, ), (1, ))
        del buf302
        buf516 = buf515
        assert_size_stride(buf516, (5, ), (1, ))
        del buf515
        buf729 = buf728
        assert_size_stride(buf729, (5, ), (1, ))
        del buf728
        buf942 = buf941
        assert_size_stride(buf942, (5, ), (1, ))
        del buf941
        buf1155 = buf1154
        assert_size_stride(buf1155, (5, ), (1, ))
        del buf1154
        buf1368 = buf1367
        assert_size_stride(buf1368, (5, ), (1, ))
        del buf1367
        buf6 = empty_strided_cuda((16, 512), (512, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_1, x_1], Original ATen: [aten.mish, aten.addmm]
        extern_kernels.addmm(arg6_1, buf5, reinterpret_tensor(arg5_1, (256, 512), (1, 256), 0), alpha=1, beta=1, out=buf6)
        del arg5_1
        del arg6_1
        del buf5
        buf10 = buf6; del buf6  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_1], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_6.run(buf10, arg7_1, arg8_1, 16, 512, stream=stream0)
        del arg7_1
        del arg8_1
        buf11 = empty_strided_cuda((16, 64, 1), (64, 1, 1024), torch.float32)
        buf12 = empty_strided_cuda((16, 64, 1), (64, 1, 1024), torch.float32)
        # Topologically Sorted Source Nodes: [], Original ATen: []
        stream0 = get_raw_stream(0)
        triton_per_fused_7.run(buf10, buf11, buf12, 1024, 8, stream=stream0)
        buf13 = empty_strided_cuda((16, 24, 512), (12288, 512, 1), torch.float32)
        buf31 = empty_strided_cuda((16, 24, 514), (12352, 514, 1), torch.float32)
        buf30 = reinterpret_tensor(buf31, (16, 24, 512), (12352, 514, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [x_4, z], Original ATen: [aten.clone, aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_clone_8.run(buf10, buf11, buf12, buf13, buf30, 196608, stream=stream0)
        buf14 = empty_strided_cuda((384, 512), (512, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_4], Original ATen: [aten.mm]
        extern_kernels.mm(reinterpret_tensor(buf13, (384, 512), (512, 1), 0), reinterpret_tensor(arg9_1, (512, 512), (1, 512), 0), out=buf14)
        buf18 = reinterpret_tensor(buf14, (16, 24, 512), (12288, 512, 1), 0); del buf14  # reuse
        buf19 = buf18; del buf18  # reuse
        # Topologically Sorted Source Nodes: [x_4, layer_norm_2, input_3], Original ATen: [aten.add, aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_add_mish_native_layer_norm_9.run(buf19, arg10_1, arg11_1, arg12_1, 384, 512, stream=stream0)
        buf20 = reinterpret_tensor(buf13, (384, 512), (512, 1), 0); del buf13  # reuse
        # Topologically Sorted Source Nodes: [x_5], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg14_1, reinterpret_tensor(buf19, (384, 512), (512, 1), 0), reinterpret_tensor(arg13_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf20)
        buf24 = reinterpret_tensor(buf20, (16, 24, 512), (12288, 512, 1), 0); del buf20  # reuse
        buf25 = buf24; del buf24  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_3, input_4], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_10.run(buf25, arg15_1, arg16_1, 384, 512, stream=stream0)
        buf26 = empty_strided_cuda((384, 4), (4, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_5], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf25, (384, 512), (512, 1), 0), reinterpret_tensor(arg17_1, (512, 4), (1, 512), 0), out=buf26)
        buf29 = reinterpret_tensor(buf31, (16, 24, 2), (12352, 514, 1), 512)  # alias
        # Topologically Sorted Source Nodes: [eps, mul, tanh, add, mul_1, log_std_1, exp, mul_4, action, pi], Original ATen: [aten.randn_like, aten.mul, aten.tanh, aten.add, aten.exp]
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_exp_mul_randn_like_tanh_11.run(buf27, buf26, arg18_1, arg19_1, arg20_1, buf29, 0, 768, stream=stream0)
        buf32 = empty_strided_cuda((384, 514), (514, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_6], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_12.run(buf31, buf32, 197376, stream=stream0)
        del buf30
        buf33 = reinterpret_tensor(buf25, (384, 512), (512, 1), 0); del buf25  # reuse
        # Topologically Sorted Source Nodes: [x_6], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf32, reinterpret_tensor(arg21_1, (514, 512), (1, 514), 0), alpha=1, beta=1, out=buf33)
        buf37 = reinterpret_tensor(buf33, (16, 24, 512), (12288, 512, 1), 0); del buf33  # reuse
        buf38 = buf37; del buf37  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_4, input_6], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_10.run(buf38, arg23_1, arg24_1, 384, 512, stream=stream0)
        buf39 = reinterpret_tensor(buf19, (384, 512), (512, 1), 0); del buf19  # reuse
        # Topologically Sorted Source Nodes: [x_7], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf38, (384, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf39)
        buf43 = reinterpret_tensor(buf39, (16, 24, 512), (12288, 512, 1), 0); del buf39  # reuse
        buf44 = buf43; del buf43  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_5, input_7], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_10.run(buf44, arg27_1, arg28_1, 384, 512, stream=stream0)
        buf45 = reinterpret_tensor(buf38, (384, 512), (512, 1), 0); del buf38  # reuse
        # Topologically Sorted Source Nodes: [x_8], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf44, (384, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf45)
        buf49 = reinterpret_tensor(buf45, (16, 24, 512), (12288, 512, 1), 0); del buf45  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_6], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_13.run(buf49, arg31_1, arg32_1, 384, 512, stream=stream0)
        buf52 = reinterpret_tensor(buf49, (16, 24, 64, 8), (12288, 512, 8, 1), 0); del buf49  # reuse
        buf69 = empty_strided_cuda((16, 24, 514), (12352, 514, 1), torch.float32)
        buf68 = reinterpret_tensor(buf69, (16, 24, 512), (12352, 514, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [x_10, z_1], Original ATen: [aten._softmax, aten.cat]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_cat_14.run(buf52, buf68, 24576, 8, stream=stream0)
        buf53 = reinterpret_tensor(buf44, (384, 512), (512, 1), 0); del buf44  # reuse
        # Topologically Sorted Source Nodes: [x_11], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg10_1, reinterpret_tensor(buf52, (384, 512), (512, 1), 0), reinterpret_tensor(arg9_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf53)
        buf57 = reinterpret_tensor(buf53, (16, 24, 512), (12288, 512, 1), 0); del buf53  # reuse
        buf58 = buf57; del buf57  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_7, input_9], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_10.run(buf58, arg11_1, arg12_1, 384, 512, stream=stream0)
        buf59 = reinterpret_tensor(buf52, (384, 512), (512, 1), 0); del buf52  # reuse
        # Topologically Sorted Source Nodes: [x_12], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg14_1, reinterpret_tensor(buf58, (384, 512), (512, 1), 0), reinterpret_tensor(arg13_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf59)
        buf63 = reinterpret_tensor(buf59, (16, 24, 512), (12288, 512, 1), 0); del buf59  # reuse
        buf64 = buf63; del buf63  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_8, input_10], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_10.run(buf64, arg15_1, arg16_1, 384, 512, stream=stream0)
        buf65 = buf26; del buf26  # reuse
        # Topologically Sorted Source Nodes: [input_11], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf64, (384, 512), (512, 1), 0), reinterpret_tensor(arg17_1, (512, 4), (1, 512), 0), out=buf65)
        buf67 = reinterpret_tensor(buf69, (16, 24, 2), (12352, 514, 1), 512)  # alias
        # Topologically Sorted Source Nodes: [eps_1, mul_6, tanh_3, add_5, mul_7, log_std_3, exp_1, mul_10, action_1, pi_1], Original ATen: [aten.randn_like, aten.mul, aten.tanh, aten.add, aten.exp]
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_exp_mul_randn_like_tanh_15.run(buf27, buf65, arg18_1, arg19_1, arg20_1, buf67, 1, 768, stream=stream0)
        buf70 = buf32; del buf32  # reuse
        # Topologically Sorted Source Nodes: [x_13], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_12.run(buf69, buf70, 197376, stream=stream0)
        del buf68
        buf71 = reinterpret_tensor(buf64, (384, 512), (512, 1), 0); del buf64  # reuse
        # Topologically Sorted Source Nodes: [x_13], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf70, reinterpret_tensor(arg21_1, (514, 512), (1, 514), 0), alpha=1, beta=1, out=buf71)
        del arg21_1
        del buf70
        buf75 = reinterpret_tensor(buf71, (16, 24, 512), (12288, 512, 1), 0); del buf71  # reuse
        buf76 = buf75; del buf75  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_9, input_12], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_10.run(buf76, arg23_1, arg24_1, 384, 512, stream=stream0)
        buf77 = reinterpret_tensor(buf58, (384, 512), (512, 1), 0); del buf58  # reuse
        # Topologically Sorted Source Nodes: [x_14], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf76, (384, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf77)
        buf81 = reinterpret_tensor(buf77, (16, 24, 512), (12288, 512, 1), 0); del buf77  # reuse
        buf82 = buf81; del buf81  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_10, input_13], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_10.run(buf82, arg27_1, arg28_1, 384, 512, stream=stream0)
        buf83 = reinterpret_tensor(buf76, (384, 512), (512, 1), 0); del buf76  # reuse
        # Topologically Sorted Source Nodes: [x_15], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf82, (384, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf83)
        buf87 = reinterpret_tensor(buf83, (16, 24, 512), (12288, 512, 1), 0); del buf83  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_11], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_13.run(buf87, arg31_1, arg32_1, 384, 512, stream=stream0)
        buf90 = reinterpret_tensor(buf87, (16, 24, 64, 8), (12288, 512, 8, 1), 0); del buf87  # reuse
        # Topologically Sorted Source Nodes: [x_17], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_16.run(buf90, 24576, 8, stream=stream0)
        buf91 = reinterpret_tensor(buf82, (384, 512), (512, 1), 0); del buf82  # reuse
        # Topologically Sorted Source Nodes: [x_18], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg10_1, reinterpret_tensor(buf90, (384, 512), (512, 1), 0), reinterpret_tensor(arg9_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf91)
        buf95 = reinterpret_tensor(buf91, (16, 24, 512), (12288, 512, 1), 0); del buf91  # reuse
        buf96 = buf95; del buf95  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_12, input_15], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_10.run(buf96, arg11_1, arg12_1, 384, 512, stream=stream0)
        buf97 = reinterpret_tensor(buf90, (384, 512), (512, 1), 0); del buf90  # reuse
        # Topologically Sorted Source Nodes: [x_19], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg14_1, reinterpret_tensor(buf96, (384, 512), (512, 1), 0), reinterpret_tensor(arg13_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf97)
        del buf96
        buf101 = reinterpret_tensor(buf97, (16, 24, 512), (12288, 512, 1), 0); del buf97  # reuse
        buf102 = buf101; del buf101  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_13, input_16], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_10.run(buf102, arg15_1, arg16_1, 384, 512, stream=stream0)
        buf103 = buf65; del buf65  # reuse
        # Topologically Sorted Source Nodes: [input_17], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf102, (384, 512), (512, 1), 0), reinterpret_tensor(arg17_1, (512, 4), (1, 512), 0), out=buf103)
        del buf102
        buf105 = empty_strided_cuda((48, 24, 2), (48, 2, 1), torch.float32)
        buf320 = empty_strided_cuda((3, 16, 512, 2), (16384, 1024, 2, 1), torch.float32)
        buf318 = reinterpret_tensor(buf320, (3, 16, 24, 2), (16384, 1024, 2, 1), 0)  # alias
        buf533 = empty_strided_cuda((3, 16, 512, 2), (16384, 1024, 2, 1), torch.float32)
        buf531 = reinterpret_tensor(buf533, (3, 16, 24, 2), (16384, 1024, 2, 1), 0)  # alias
        buf746 = empty_strided_cuda((3, 16, 512, 2), (16384, 1024, 2, 1), torch.float32)
        buf744 = reinterpret_tensor(buf746, (3, 16, 24, 2), (16384, 1024, 2, 1), 0)  # alias
        buf959 = empty_strided_cuda((3, 16, 512, 2), (16384, 1024, 2, 1), torch.float32)
        buf957 = reinterpret_tensor(buf959, (3, 16, 24, 2), (16384, 1024, 2, 1), 0)  # alias
        buf1172 = empty_strided_cuda((3, 16, 512, 2), (16384, 1024, 2, 1), torch.float32)
        buf1170 = reinterpret_tensor(buf1172, (3, 16, 24, 2), (16384, 1024, 2, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [pi_actions, actions_1, actions_2, actions_3, actions_4, actions_5], Original ATen: [aten.stack, aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_stack_17.run(buf29, buf67, buf103, arg18_1, buf104, arg19_1, arg20_1, buf105, buf318, buf531, buf744, buf957, buf1170, 2304, stream=stream0)
        del buf103
        del buf104
        del buf29
        del buf31
        del buf67
        del buf69
        buf107 = empty_strided_cuda((3, 16, 512, 2), (16384, 1024, 2, 1), torch.float32)
        # Topologically Sorted Source Nodes: [actions], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_18.run(buf105, arg34_1, arg33_1, buf106, buf107, 49152, stream=stream0)
        del arg33_1
        del arg34_1
        del buf105
        del buf106
        buf108 = empty_strided_cuda((16, 512, 514), (263168, 514, 1), torch.float32)
        buf121 = empty_strided_cuda((16, 512, 514), (263168, 514, 1), torch.float32)
        # Topologically Sorted Source Nodes: [z_3, z_4], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_19.run(buf10, buf11, buf12, buf107, buf108, buf121, 4210688, stream=stream0)
        buf109 = empty_strided_cuda((8192, 516), (516, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_20], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf108, buf109, 4227072, stream=stream0)
        buf111 = empty_strided_cuda((8192, 512), (512, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_20], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf109, buf110, alpha=1, beta=1, out=buf111)
        del buf110
        buf122 = buf109; del buf109  # reuse
        # Topologically Sorted Source Nodes: [x_24], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf121, buf122, 4227072, stream=stream0)
        buf124 = empty_strided_cuda((8192, 512), (512, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_24], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf122, buf123, alpha=1, beta=1, out=buf124)
        del buf123
        buf128 = reinterpret_tensor(buf124, (16, 512, 512), (262144, 512, 1), 0); del buf124  # reuse
        buf129 = buf128; del buf128  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_16, input_21], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf129, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf130 = empty_strided_cuda((8192, 512), (512, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_25], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf129, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf130)
        buf134 = reinterpret_tensor(buf130, (16, 512, 512), (262144, 512, 1), 0); del buf130  # reuse
        buf135 = buf134; del buf134  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_17, input_22], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf135, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf136 = reinterpret_tensor(buf129, (8192, 512), (512, 1), 0); del buf129  # reuse
        # Topologically Sorted Source Nodes: [x_26], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf135, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf136)
        buf140 = reinterpret_tensor(buf136, (16, 512, 512), (262144, 512, 1), 0); del buf136  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_18], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf140, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf143 = reinterpret_tensor(buf140, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf140  # reuse
        # Topologically Sorted Source Nodes: [x_28], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf143, 524288, 8, stream=stream0)
        buf154 = buf121; del buf121  # reuse
        buf167 = buf108; del buf108  # reuse
        # Topologically Sorted Source Nodes: [z_5, z_6], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_24.run(buf143, buf107, buf154, buf167, 4210688, stream=stream0)
        buf144 = reinterpret_tensor(buf135, (8192, 512), (512, 1), 0); del buf135  # reuse
        # Topologically Sorted Source Nodes: [x_29], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf143, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf144)
        buf155 = buf122; del buf122  # reuse
        # Topologically Sorted Source Nodes: [x_31], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf154, buf155, 4227072, stream=stream0)
        buf157 = reinterpret_tensor(buf143, (8192, 512), (512, 1), 0); del buf143  # reuse
        # Topologically Sorted Source Nodes: [x_31], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf155, buf156, alpha=1, beta=1, out=buf157)
        del buf156
        buf115 = reinterpret_tensor(buf111, (16, 512, 512), (262144, 512, 1), 0); del buf111  # reuse
        buf116 = buf115; del buf115  # reuse
        buf161 = reinterpret_tensor(buf157, (16, 512, 512), (262144, 512, 1), 0); del buf157  # reuse
        buf162 = buf161; del buf161  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_14, input_18, layer_norm_21, input_27], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_25.run(buf116, buf162, arg37_1, arg38_1, 8192, 512, stream=stream0)
        buf168 = buf155; del buf155  # reuse
        # Topologically Sorted Source Nodes: [x_35], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf167, buf168, 4227072, stream=stream0)
        buf170 = empty_strided_cuda((8192, 512), (512, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_35], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf168, buf169, alpha=1, beta=1, out=buf170)
        del buf169
        buf117 = empty_strided_cuda((8192, 512), (512, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_21], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf116, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf117)
        buf163 = reinterpret_tensor(buf116, (8192, 512), (512, 1), 0); del buf116  # reuse
        # Topologically Sorted Source Nodes: [x_32], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf162, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf163)
        buf174 = reinterpret_tensor(buf170, (16, 512, 512), (262144, 512, 1), 0); del buf170  # reuse
        buf175 = buf174; del buf174  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_23, input_30], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf175, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf176 = reinterpret_tensor(buf162, (8192, 512), (512, 1), 0); del buf162  # reuse
        # Topologically Sorted Source Nodes: [x_36], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf175, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf176)
        buf180 = reinterpret_tensor(buf176, (16, 512, 512), (262144, 512, 1), 0); del buf176  # reuse
        buf181 = buf180; del buf180  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_24, input_31], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf181, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf182 = reinterpret_tensor(buf175, (8192, 512), (512, 1), 0); del buf175  # reuse
        # Topologically Sorted Source Nodes: [x_37], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf181, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf182)
        buf186 = reinterpret_tensor(buf182, (16, 512, 512), (262144, 512, 1), 0); del buf182  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_25], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf186, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf189 = reinterpret_tensor(buf186, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf186  # reuse
        # Topologically Sorted Source Nodes: [x_39], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf189, 524288, 8, stream=stream0)
        buf200 = buf167; del buf167  # reuse
        buf213 = buf154; del buf154  # reuse
        # Topologically Sorted Source Nodes: [z_7, z_8], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_26.run(buf189, buf107, buf200, buf213, 4210688, stream=stream0)
        buf190 = reinterpret_tensor(buf181, (8192, 512), (512, 1), 0); del buf181  # reuse
        # Topologically Sorted Source Nodes: [x_40], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf189, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf190)
        buf148 = reinterpret_tensor(buf144, (16, 512, 512), (262144, 512, 1), 0); del buf144  # reuse
        buf149 = buf148; del buf148  # reuse
        buf194 = reinterpret_tensor(buf190, (16, 512, 512), (262144, 512, 1), 0); del buf190  # reuse
        buf195 = buf194; del buf194  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_19, input_24, layer_norm_26, input_33], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_25.run(buf149, buf195, arg47_1, arg48_1, 8192, 512, stream=stream0)
        buf201 = buf168; del buf168  # reuse
        # Topologically Sorted Source Nodes: [x_42], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf200, buf201, 4227072, stream=stream0)
        buf203 = reinterpret_tensor(buf189, (8192, 512), (512, 1), 0); del buf189  # reuse
        # Topologically Sorted Source Nodes: [x_42], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf201, buf202, alpha=1, beta=1, out=buf203)
        del buf202
        buf214 = buf201; del buf201  # reuse
        # Topologically Sorted Source Nodes: [x_46], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf213, buf214, 4227072, stream=stream0)
        buf216 = empty_strided_cuda((8192, 512), (512, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_46], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf214, buf215, alpha=1, beta=1, out=buf216)
        del buf215
        buf150 = empty_strided_cuda((8192, 512), (512, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_30], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf149, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf150)
        buf196 = reinterpret_tensor(buf149, (8192, 512), (512, 1), 0); del buf149  # reuse
        # Topologically Sorted Source Nodes: [x_41], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf195, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf196)
        buf207 = reinterpret_tensor(buf203, (16, 512, 512), (262144, 512, 1), 0); del buf203  # reuse
        buf208 = buf207; del buf207  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_28, input_36], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf208, arg37_1, arg38_1, 8192, 512, stream=stream0)
        buf220 = reinterpret_tensor(buf216, (16, 512, 512), (262144, 512, 1), 0); del buf216  # reuse
        buf221 = buf220; del buf220  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_30, input_39], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf221, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf209 = reinterpret_tensor(buf195, (8192, 512), (512, 1), 0); del buf195  # reuse
        # Topologically Sorted Source Nodes: [x_43], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf208, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf209)
        buf271 = reinterpret_tensor(buf117, (16, 512, 512), (262144, 512, 1), 0); del buf117  # reuse
        buf272 = buf271; del buf271  # reuse
        buf280 = reinterpret_tensor(buf163, (16, 512, 512), (262144, 512, 1), 0); del buf163  # reuse
        buf281 = buf280; del buf280  # reuse
        buf289 = reinterpret_tensor(buf209, (16, 512, 512), (262144, 512, 1), 0); del buf209  # reuse
        buf290 = buf289; del buf289  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_15, layer_norm_22, layer_norm_29, input_19, input_28, input_37], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_27.run(buf272, buf281, buf290, arg41_1, arg42_1, 8192, 512, stream=stream0)
        buf222 = reinterpret_tensor(buf208, (8192, 512), (512, 1), 0); del buf208  # reuse
        # Topologically Sorted Source Nodes: [x_47], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf221, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf222)
        buf273 = empty_strided_cuda((8192, 101), (101, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_20], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf272, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf273)
        buf282 = empty_strided_cuda((8192, 101), (101, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_29], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf281, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf282)
        buf291 = empty_strided_cuda((8192, 101), (101, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_38], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf290, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf291)
        buf226 = reinterpret_tensor(buf222, (16, 512, 512), (262144, 512, 1), 0); del buf222  # reuse
        buf227 = buf226; del buf226  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_31, input_40], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf227, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf228 = reinterpret_tensor(buf290, (8192, 512), (512, 1), 0); del buf290  # reuse
        # Topologically Sorted Source Nodes: [x_48], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf227, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf228)
        buf232 = reinterpret_tensor(buf228, (16, 512, 512), (262144, 512, 1), 0); del buf228  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_32], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf232, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf235 = reinterpret_tensor(buf232, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf232  # reuse
        # Topologically Sorted Source Nodes: [x_50], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf235, 524288, 8, stream=stream0)
        buf236 = reinterpret_tensor(buf227, (8192, 512), (512, 1), 0); del buf227  # reuse
        # Topologically Sorted Source Nodes: [x_51], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf235, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf236)
        buf246 = reinterpret_tensor(buf281, (8192, 512), (512, 1), 0); del buf281  # reuse
        # Topologically Sorted Source Nodes: [x_53], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg10_1, reinterpret_tensor(buf235, (8192, 512), (512, 1), 0), reinterpret_tensor(arg9_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf246)
        buf240 = reinterpret_tensor(buf236, (16, 512, 512), (262144, 512, 1), 0); del buf236  # reuse
        buf241 = buf240; del buf240  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_33, input_42], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf241, arg47_1, arg48_1, 8192, 512, stream=stream0)
        buf250 = reinterpret_tensor(buf246, (16, 512, 512), (262144, 512, 1), 0); del buf246  # reuse
        buf251 = buf250; del buf250  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_35, input_45], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf251, arg11_1, arg12_1, 8192, 512, stream=stream0)
        buf242 = reinterpret_tensor(buf272, (8192, 512), (512, 1), 0); del buf272  # reuse
        # Topologically Sorted Source Nodes: [x_52], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf241, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf242)
        buf277 = reinterpret_tensor(buf150, (16, 512, 512), (262144, 512, 1), 0); del buf150  # reuse
        buf278 = buf277; del buf277  # reuse
        buf286 = reinterpret_tensor(buf196, (16, 512, 512), (262144, 512, 1), 0); del buf196  # reuse
        buf287 = buf286; del buf286  # reuse
        buf296 = reinterpret_tensor(buf242, (16, 512, 512), (262144, 512, 1), 0); del buf242  # reuse
        buf297 = buf296; del buf296  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_20, layer_norm_27, layer_norm_34, input_25, input_34, input_43], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_27.run(buf278, buf287, buf297, arg51_1, arg52_1, 8192, 512, stream=stream0)
        buf252 = reinterpret_tensor(buf241, (8192, 512), (512, 1), 0); del buf241  # reuse
        # Topologically Sorted Source Nodes: [x_54], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg14_1, reinterpret_tensor(buf251, (8192, 512), (512, 1), 0), reinterpret_tensor(arg13_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf252)
        buf279 = empty_strided_cuda((8192, 1), (1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_26], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf278, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf279)
        buf288 = empty_strided_cuda((8192, 1), (1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_35], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf287, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf288)
        buf298 = empty_strided_cuda((8192, 1), (1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_44], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf297, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf298)
        buf256 = reinterpret_tensor(buf252, (16, 512, 512), (262144, 512, 1), 0); del buf252  # reuse
        buf257 = buf256; del buf256  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_36, input_46], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf257, arg15_1, arg16_1, 8192, 512, stream=stream0)
        buf258 = empty_strided_cuda((8192, 4), (4, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_47], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf257, (8192, 512), (512, 1), 0), reinterpret_tensor(arg17_1, (512, 4), (1, 512), 0), out=buf258)
        buf260 = buf213; del buf213  # reuse
        # Topologically Sorted Source Nodes: [z_9], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_28.run(buf235, buf258, arg18_1, buf259, arg19_1, arg20_1, buf260, 4210688, stream=stream0)
        buf261 = empty_strided_cuda((5, 8192, 512), (4194304, 512, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_55], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf260, (5, 8192, 514), (0, 514, 1), 0), reinterpret_tensor(arg55_1, (5, 514, 512), (263168, 1, 514), 0), out=buf261)
        buf265 = reinterpret_tensor(buf261, (5, 16, 512, 512), (4194304, 262144, 512, 1), 0); del buf261  # reuse
        buf266 = buf265; del buf265  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_37, input_48], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mish_mul_native_layer_norm_29.run(buf266, arg56_1, arg57_1, arg58_1, 40960, 512, stream=stream0)
        buf267 = empty_strided_cuda((5, 8192, 512), (4194304, 512, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_57], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf266, (5, 8192, 512), (4194304, 512, 1), 0), reinterpret_tensor(arg59_1, (5, 512, 512), (262144, 1, 512), 0), out=buf267)
        buf299 = reinterpret_tensor(buf267, (5, 16, 512, 512), (4194304, 262144, 512, 1), 0); del buf267  # reuse
        buf300 = buf299; del buf299  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_38, input_49], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mish_mul_native_layer_norm_29.run(buf300, arg60_1, arg61_1, arg62_1, 40960, 512, stream=stream0)
        buf301 = empty_strided_cuda((5, 8192, 101), (827392, 101, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_50], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf300, (5, 8192, 512), (4194304, 512, 1), 0), reinterpret_tensor(arg63_1, (5, 512, 101), (51712, 1, 512), 0), out=buf301)
        buf304 = reinterpret_tensor(buf259, (2, 16, 512, 1), (8192, 512, 1, 16384), 0); del buf259  # reuse
        buf306 = buf304; del buf304  # reuse
        # Topologically Sorted Source Nodes: [x_58, dreg_bins_3, mul_38, x_59], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum]
        stream0 = get_raw_stream(0)
        triton_red_fused__softmax_linspace_mul_sum_30.run(buf306, buf303, arg64_1, buf301, 16384, 101, stream=stream0)
        del buf303
        buf274 = empty_strided_cuda((16, 512, 1), (512, 1, 8192), torch.float32)
        buf276 = buf274; del buf274  # reuse
        buf295 = buf276; del buf276  # reuse
        buf307 = reinterpret_tensor(buf298, (16, 512, 1), (512, 1, 8192), 0); del buf298  # reuse
        buf308 = reinterpret_tensor(buf295, (16, 512), (512, 1), 0); del buf295  # reuse
        # Topologically Sorted Source Nodes: [x_22, dreg_bins, mul_19, x_23, sign, abs_1, exp_3, sub_12, mul_22, G, sigmoid, gt, add_17, termination_1, sub_15, mul_25, x_33, dreg_bins_1, mul_23, x_34, sign_1, abs_2, exp_4, sub_14, reward_1, mul_26, G_1, sigmoid_1, gt_1, float_2, add_19, termination_2, sub_17, mul_29, x_44, dreg_bins_2, mul_27, x_45, sign_2, abs_3, exp_5, sub_16, reward_2, mul_30, G_2, sigmoid_2, gt_2, float_3, add_21, termination_3, sub_22, mul_37, sign_3, abs_4, exp_7, sub_23, Q, sum_13, truediv_4, mul_40, value_22], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum, aten.sign, aten.abs, aten.exp, aten.sub, aten.add, aten.sigmoid, aten.gt, aten.clamp, aten.rsub, aten._to_copy, aten.div, aten.nan_to_num]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_31.run(buf308, buf307, buf273, buf282, buf291, buf279, arg54_1, buf288, buf306, 8192, 101, stream=stream0)
        del buf306
        # Topologically Sorted Source Nodes: [topk], Original ATen: [aten.topk]
        buf309 = torch.ops.aten.topk.default(buf308, 64, 1)
        buf311 = buf309[1]
        assert_size_stride(buf311, (16, 64), (64, 1))
        del buf309
        buf312 = empty_strided_cuda((16, 1), (1, 16), torch.float32)
        buf313 = empty_strided_cuda((16, 1), (1, 16), torch.float32)
        buf315 = empty_strided_cuda((1, 16, 1), (16, 1, 16), torch.float32)
        # Topologically Sorted Source Nodes: [elite_value, amax, sub_24, mul_41, score, sum_14, sum_15], Original ATen: [aten.gather, aten.amax, aten.sub, aten.mul, aten.exp, aten.sum]
        stream0 = get_raw_stream(0)
        triton_per_fused_amax_exp_gather_mul_sub_sum_32.run(buf311, buf308, buf312, buf313, buf315, 16, 64, stream=stream0)
        buf314 = empty_strided_cuda((3, 16, 2), (32, 2, 1), torch.float32)
        buf316 = empty_strided_cuda((3, 16, 2), (32, 2, 1), torch.float32)
        # Topologically Sorted Source Nodes: [elite_actions, mul_42, sum_16, sub_25, pow_9, mul_43, sum_17], Original ATen: [aten.gather, aten.mul, aten.sum, aten.sub, aten.pow]
        stream0 = get_raw_stream(0)
        triton_per_fused_gather_mul_pow_sub_sum_33.run(buf311, buf308, buf312, buf313, buf107, buf315, buf314, buf316, 96, 64, stream=stream0)
        del buf107
        del buf311
        buf319 = reinterpret_tensor(buf320, (3, 16, 488, 2), (16384, 1024, 2, 1), 48)  # alias
        # Topologically Sorted Source Nodes: [noise_1, mul_44, add_29, sample_1], Original ATen: [aten.randn, aten.mul, aten.add, aten.clamp]
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_clamp_mul_randn_34.run(buf27, buf314, buf315, buf316, buf319, 5, 46848, stream=stream0)
        buf321 = buf260; del buf260  # reuse
        buf334 = buf200; del buf200  # reuse
        # Topologically Sorted Source Nodes: [z_10, z_11], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_19.run(buf10, buf11, buf12, buf320, buf321, buf334, 4210688, stream=stream0)
        del buf318
        del buf319
        buf322 = buf214; del buf214  # reuse
        # Topologically Sorted Source Nodes: [x_60], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf321, buf322, 4227072, stream=stream0)
        buf324 = reinterpret_tensor(buf235, (8192, 512), (512, 1), 0); del buf235  # reuse
        # Topologically Sorted Source Nodes: [x_60], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf322, buf323, alpha=1, beta=1, out=buf324)
        del buf323
        buf335 = buf322; del buf322  # reuse
        # Topologically Sorted Source Nodes: [x_64], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf334, buf335, 4227072, stream=stream0)
        buf337 = reinterpret_tensor(buf257, (8192, 512), (512, 1), 0); del buf257  # reuse
        # Topologically Sorted Source Nodes: [x_64], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf335, buf336, alpha=1, beta=1, out=buf337)
        del buf336
        buf341 = reinterpret_tensor(buf337, (16, 512, 512), (262144, 512, 1), 0); del buf337  # reuse
        buf342 = buf341; del buf341  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_41, input_54], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf342, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf343 = reinterpret_tensor(buf297, (8192, 512), (512, 1), 0); del buf297  # reuse
        # Topologically Sorted Source Nodes: [x_65], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf342, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf343)
        buf347 = reinterpret_tensor(buf343, (16, 512, 512), (262144, 512, 1), 0); del buf343  # reuse
        buf348 = buf347; del buf347  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_42, input_55], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf348, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf349 = reinterpret_tensor(buf342, (8192, 512), (512, 1), 0); del buf342  # reuse
        # Topologically Sorted Source Nodes: [x_66], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf348, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf349)
        buf353 = reinterpret_tensor(buf349, (16, 512, 512), (262144, 512, 1), 0); del buf349  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_43], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf353, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf356 = reinterpret_tensor(buf353, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf353  # reuse
        # Topologically Sorted Source Nodes: [x_68], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf356, 524288, 8, stream=stream0)
        buf367 = buf334; del buf334  # reuse
        buf380 = buf321; del buf321  # reuse
        # Topologically Sorted Source Nodes: [z_12, z_13], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_24.run(buf356, buf320, buf367, buf380, 4210688, stream=stream0)
        buf357 = reinterpret_tensor(buf348, (8192, 512), (512, 1), 0); del buf348  # reuse
        # Topologically Sorted Source Nodes: [x_69], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf356, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf357)
        buf368 = buf335; del buf335  # reuse
        # Topologically Sorted Source Nodes: [x_71], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf367, buf368, 4227072, stream=stream0)
        buf370 = reinterpret_tensor(buf356, (8192, 512), (512, 1), 0); del buf356  # reuse
        # Topologically Sorted Source Nodes: [x_71], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf368, buf369, alpha=1, beta=1, out=buf370)
        del buf369
        buf328 = reinterpret_tensor(buf324, (16, 512, 512), (262144, 512, 1), 0); del buf324  # reuse
        buf329 = buf328; del buf328  # reuse
        buf374 = reinterpret_tensor(buf370, (16, 512, 512), (262144, 512, 1), 0); del buf370  # reuse
        buf375 = buf374; del buf374  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_39, input_51, layer_norm_46, input_60], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_25.run(buf329, buf375, arg37_1, arg38_1, 8192, 512, stream=stream0)
        buf381 = buf368; del buf368  # reuse
        # Topologically Sorted Source Nodes: [x_75], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf380, buf381, 4227072, stream=stream0)
        buf383 = reinterpret_tensor(buf287, (8192, 512), (512, 1), 0); del buf287  # reuse
        # Topologically Sorted Source Nodes: [x_75], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf381, buf382, alpha=1, beta=1, out=buf383)
        del buf382
        buf330 = reinterpret_tensor(buf278, (8192, 512), (512, 1), 0); del buf278  # reuse
        # Topologically Sorted Source Nodes: [x_61], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf329, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf330)
        buf376 = reinterpret_tensor(buf329, (8192, 512), (512, 1), 0); del buf329  # reuse
        # Topologically Sorted Source Nodes: [x_72], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf375, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf376)
        buf387 = reinterpret_tensor(buf383, (16, 512, 512), (262144, 512, 1), 0); del buf383  # reuse
        buf388 = buf387; del buf387  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_48, input_63], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf388, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf389 = reinterpret_tensor(buf375, (8192, 512), (512, 1), 0); del buf375  # reuse
        # Topologically Sorted Source Nodes: [x_76], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf388, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf389)
        buf393 = reinterpret_tensor(buf389, (16, 512, 512), (262144, 512, 1), 0); del buf389  # reuse
        buf394 = buf393; del buf393  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_49, input_64], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf394, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf395 = reinterpret_tensor(buf388, (8192, 512), (512, 1), 0); del buf388  # reuse
        # Topologically Sorted Source Nodes: [x_77], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf394, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf395)
        buf399 = reinterpret_tensor(buf395, (16, 512, 512), (262144, 512, 1), 0); del buf395  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_50], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf399, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf402 = reinterpret_tensor(buf399, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf399  # reuse
        # Topologically Sorted Source Nodes: [x_79], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf402, 524288, 8, stream=stream0)
        buf413 = buf380; del buf380  # reuse
        buf426 = buf367; del buf367  # reuse
        # Topologically Sorted Source Nodes: [z_14, z_15], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_26.run(buf402, buf320, buf413, buf426, 4210688, stream=stream0)
        buf403 = reinterpret_tensor(buf394, (8192, 512), (512, 1), 0); del buf394  # reuse
        # Topologically Sorted Source Nodes: [x_80], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf402, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf403)
        buf361 = reinterpret_tensor(buf357, (16, 512, 512), (262144, 512, 1), 0); del buf357  # reuse
        buf362 = buf361; del buf361  # reuse
        buf407 = reinterpret_tensor(buf403, (16, 512, 512), (262144, 512, 1), 0); del buf403  # reuse
        buf408 = buf407; del buf407  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_44, input_57, layer_norm_51, input_66], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_25.run(buf362, buf408, arg47_1, arg48_1, 8192, 512, stream=stream0)
        buf414 = buf381; del buf381  # reuse
        # Topologically Sorted Source Nodes: [x_82], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf413, buf414, 4227072, stream=stream0)
        buf416 = reinterpret_tensor(buf402, (8192, 512), (512, 1), 0); del buf402  # reuse
        # Topologically Sorted Source Nodes: [x_82], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf414, buf415, alpha=1, beta=1, out=buf416)
        del buf415
        buf427 = buf414; del buf414  # reuse
        # Topologically Sorted Source Nodes: [x_86], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf426, buf427, 4227072, stream=stream0)
        buf429 = reinterpret_tensor(buf251, (8192, 512), (512, 1), 0); del buf251  # reuse
        # Topologically Sorted Source Nodes: [x_86], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf427, buf428, alpha=1, beta=1, out=buf429)
        del buf428
        buf363 = reinterpret_tensor(buf221, (8192, 512), (512, 1), 0); del buf221  # reuse
        # Topologically Sorted Source Nodes: [x_70], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf362, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf363)
        buf409 = reinterpret_tensor(buf362, (8192, 512), (512, 1), 0); del buf362  # reuse
        # Topologically Sorted Source Nodes: [x_81], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf408, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf409)
        buf420 = reinterpret_tensor(buf416, (16, 512, 512), (262144, 512, 1), 0); del buf416  # reuse
        buf421 = buf420; del buf420  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_53, input_69], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf421, arg37_1, arg38_1, 8192, 512, stream=stream0)
        buf433 = reinterpret_tensor(buf429, (16, 512, 512), (262144, 512, 1), 0); del buf429  # reuse
        buf434 = buf433; del buf433  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_55, input_72], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf434, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf422 = reinterpret_tensor(buf408, (8192, 512), (512, 1), 0); del buf408  # reuse
        # Topologically Sorted Source Nodes: [x_83], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf421, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf422)
        buf484 = reinterpret_tensor(buf330, (16, 512, 512), (262144, 512, 1), 0); del buf330  # reuse
        buf485 = buf484; del buf484  # reuse
        buf493 = reinterpret_tensor(buf376, (16, 512, 512), (262144, 512, 1), 0); del buf376  # reuse
        buf494 = buf493; del buf493  # reuse
        buf502 = reinterpret_tensor(buf422, (16, 512, 512), (262144, 512, 1), 0); del buf422  # reuse
        buf503 = buf502; del buf502  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_40, layer_norm_47, layer_norm_54, input_52, input_61, input_70], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_27.run(buf485, buf494, buf503, arg41_1, arg42_1, 8192, 512, stream=stream0)
        buf435 = reinterpret_tensor(buf421, (8192, 512), (512, 1), 0); del buf421  # reuse
        # Topologically Sorted Source Nodes: [x_87], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf434, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf435)
        buf486 = buf291; del buf291  # reuse
        # Topologically Sorted Source Nodes: [input_53], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf485, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf486)
        buf495 = buf282; del buf282  # reuse
        # Topologically Sorted Source Nodes: [input_62], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf494, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf495)
        buf504 = buf273; del buf273  # reuse
        # Topologically Sorted Source Nodes: [input_71], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf503, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf504)
        buf439 = reinterpret_tensor(buf435, (16, 512, 512), (262144, 512, 1), 0); del buf435  # reuse
        buf440 = buf439; del buf439  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_56, input_73], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf440, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf441 = reinterpret_tensor(buf503, (8192, 512), (512, 1), 0); del buf503  # reuse
        # Topologically Sorted Source Nodes: [x_88], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf440, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf441)
        buf445 = reinterpret_tensor(buf441, (16, 512, 512), (262144, 512, 1), 0); del buf441  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_57], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf445, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf448 = reinterpret_tensor(buf445, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf445  # reuse
        # Topologically Sorted Source Nodes: [x_90], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf448, 524288, 8, stream=stream0)
        buf449 = reinterpret_tensor(buf440, (8192, 512), (512, 1), 0); del buf440  # reuse
        # Topologically Sorted Source Nodes: [x_91], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf448, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf449)
        buf459 = reinterpret_tensor(buf494, (8192, 512), (512, 1), 0); del buf494  # reuse
        # Topologically Sorted Source Nodes: [x_93], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg10_1, reinterpret_tensor(buf448, (8192, 512), (512, 1), 0), reinterpret_tensor(arg9_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf459)
        buf453 = reinterpret_tensor(buf449, (16, 512, 512), (262144, 512, 1), 0); del buf449  # reuse
        buf454 = buf453; del buf453  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_58, input_75], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf454, arg47_1, arg48_1, 8192, 512, stream=stream0)
        buf463 = reinterpret_tensor(buf459, (16, 512, 512), (262144, 512, 1), 0); del buf459  # reuse
        buf464 = buf463; del buf463  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_60, input_78], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf464, arg11_1, arg12_1, 8192, 512, stream=stream0)
        buf455 = reinterpret_tensor(buf485, (8192, 512), (512, 1), 0); del buf485  # reuse
        # Topologically Sorted Source Nodes: [x_92], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf454, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf455)
        buf490 = reinterpret_tensor(buf363, (16, 512, 512), (262144, 512, 1), 0); del buf363  # reuse
        buf491 = buf490; del buf490  # reuse
        buf499 = reinterpret_tensor(buf409, (16, 512, 512), (262144, 512, 1), 0); del buf409  # reuse
        buf500 = buf499; del buf499  # reuse
        buf509 = reinterpret_tensor(buf455, (16, 512, 512), (262144, 512, 1), 0); del buf455  # reuse
        buf510 = buf509; del buf509  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_45, layer_norm_52, layer_norm_59, input_58, input_67, input_76], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_27.run(buf491, buf500, buf510, arg51_1, arg52_1, 8192, 512, stream=stream0)
        buf465 = reinterpret_tensor(buf454, (8192, 512), (512, 1), 0); del buf454  # reuse
        # Topologically Sorted Source Nodes: [x_94], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg14_1, reinterpret_tensor(buf464, (8192, 512), (512, 1), 0), reinterpret_tensor(arg13_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf465)
        buf492 = reinterpret_tensor(buf308, (8192, 1), (1, 1), 0); del buf308  # reuse
        # Topologically Sorted Source Nodes: [input_59], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf491, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf492)
        buf501 = reinterpret_tensor(buf307, (8192, 1), (1, 1), 0); del buf307  # reuse
        # Topologically Sorted Source Nodes: [input_68], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf500, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf501)
        buf511 = buf288; del buf288  # reuse
        # Topologically Sorted Source Nodes: [input_77], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf510, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf511)
        buf469 = reinterpret_tensor(buf465, (16, 512, 512), (262144, 512, 1), 0); del buf465  # reuse
        buf470 = buf469; del buf469  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_61, input_79], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf470, arg15_1, arg16_1, 8192, 512, stream=stream0)
        buf471 = buf258; del buf258  # reuse
        # Topologically Sorted Source Nodes: [input_80], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf470, (8192, 512), (512, 1), 0), reinterpret_tensor(arg17_1, (512, 4), (1, 512), 0), out=buf471)
        buf473 = buf426; del buf426  # reuse
        # Topologically Sorted Source Nodes: [z_16], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_28.run(buf448, buf471, arg18_1, buf472, arg19_1, arg20_1, buf473, 4210688, stream=stream0)
        buf474 = reinterpret_tensor(buf300, (5, 8192, 512), (4194304, 512, 1), 0); del buf300  # reuse
        # Topologically Sorted Source Nodes: [x_95], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf473, (5, 8192, 514), (0, 514, 1), 0), reinterpret_tensor(arg55_1, (5, 514, 512), (263168, 1, 514), 0), out=buf474)
        buf478 = reinterpret_tensor(buf474, (5, 16, 512, 512), (4194304, 262144, 512, 1), 0); del buf474  # reuse
        buf479 = buf478; del buf478  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_62, input_81], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mish_mul_native_layer_norm_29.run(buf479, arg56_1, arg57_1, arg58_1, 40960, 512, stream=stream0)
        buf480 = reinterpret_tensor(buf266, (5, 8192, 512), (4194304, 512, 1), 0); del buf266  # reuse
        # Topologically Sorted Source Nodes: [x_97], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf479, (5, 8192, 512), (4194304, 512, 1), 0), reinterpret_tensor(arg59_1, (5, 512, 512), (262144, 1, 512), 0), out=buf480)
        buf512 = reinterpret_tensor(buf480, (5, 16, 512, 512), (4194304, 262144, 512, 1), 0); del buf480  # reuse
        buf513 = buf512; del buf512  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_63, input_82], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mish_mul_native_layer_norm_29.run(buf513, arg60_1, arg61_1, arg62_1, 40960, 512, stream=stream0)
        buf514 = buf301; del buf301  # reuse
        # Topologically Sorted Source Nodes: [input_83], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf513, (5, 8192, 512), (4194304, 512, 1), 0), reinterpret_tensor(arg63_1, (5, 512, 101), (51712, 1, 512), 0), out=buf514)
        buf517 = reinterpret_tensor(buf472, (2, 16, 512, 1), (8192, 512, 1, 16384), 0); del buf472  # reuse
        buf519 = buf517; del buf517  # reuse
        # Topologically Sorted Source Nodes: [x_98, dreg_bins_7, mul_64, x_99], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum]
        stream0 = get_raw_stream(0)
        triton_red_fused__softmax_linspace_mul_sum_30.run(buf519, buf516, arg64_1, buf514, 16384, 101, stream=stream0)
        del buf516
        buf487 = reinterpret_tensor(buf279, (16, 512, 1), (512, 1, 8192), 0); del buf279  # reuse
        buf489 = buf487; del buf487  # reuse
        buf508 = buf489; del buf489  # reuse
        buf520 = reinterpret_tensor(buf511, (16, 512, 1), (512, 1, 8192), 0); del buf511  # reuse
        buf521 = reinterpret_tensor(buf508, (16, 512), (512, 1), 0); del buf508  # reuse
        # Topologically Sorted Source Nodes: [x_62, dreg_bins_4, mul_45, x_63, sign_4, abs_5, exp_9, sub_26, mul_48, G_3, sigmoid_3, gt_3, add_31, termination_5, sub_29, mul_51, x_73, dreg_bins_5, mul_49, x_74, sign_5, abs_6, exp_10, sub_28, reward_4, mul_52, G_4, sigmoid_4, gt_4, float_5, add_33, termination_6, sub_31, mul_55, x_84, dreg_bins_6, mul_53, x_85, sign_6, abs_7, exp_11, sub_30, reward_5, mul_56, G_5, sigmoid_5, gt_5, float_6, add_35, termination_7, sub_36, mul_63, sign_7, abs_8, exp_13, sub_37, Q_1, sum_24, truediv_9, mul_66, value_36], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum, aten.sign, aten.abs, aten.exp, aten.sub, aten.add, aten.sigmoid, aten.gt, aten.clamp, aten.rsub, aten._to_copy, aten.div, aten.nan_to_num]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_31.run(buf521, buf520, buf486, buf495, buf504, buf492, arg54_1, buf501, buf519, 8192, 101, stream=stream0)
        del buf519
        # Topologically Sorted Source Nodes: [topk_1], Original ATen: [aten.topk]
        buf522 = torch.ops.aten.topk.default(buf521, 64, 1)
        buf524 = buf522[1]
        assert_size_stride(buf524, (16, 64), (64, 1))
        del buf522
        buf525 = reinterpret_tensor(buf315, (16, 1), (1, 16), 0); del buf315  # reuse
        buf526 = buf313; del buf313  # reuse
        buf528 = reinterpret_tensor(buf312, (1, 16, 1), (16, 1, 16), 0); del buf312  # reuse
        # Topologically Sorted Source Nodes: [elite_value_1, amax_1, sub_38, mul_67, score_2, sum_25, sum_26], Original ATen: [aten.gather, aten.amax, aten.sub, aten.mul, aten.exp, aten.sum]
        stream0 = get_raw_stream(0)
        triton_per_fused_amax_exp_gather_mul_sub_sum_32.run(buf524, buf521, buf525, buf526, buf528, 16, 64, stream=stream0)
        buf527 = buf316; del buf316  # reuse
        buf529 = buf314; del buf314  # reuse
        # Topologically Sorted Source Nodes: [elite_actions_1, mul_68, sum_27, sub_39, pow_12, mul_69, sum_28], Original ATen: [aten.gather, aten.mul, aten.sum, aten.sub, aten.pow]
        stream0 = get_raw_stream(0)
        triton_per_fused_gather_mul_pow_sub_sum_33.run(buf524, buf521, buf525, buf526, buf320, buf528, buf527, buf529, 96, 64, stream=stream0)
        del buf320
        del buf524
        buf532 = reinterpret_tensor(buf533, (3, 16, 488, 2), (16384, 1024, 2, 1), 48)  # alias
        # Topologically Sorted Source Nodes: [noise_2, mul_70, add_43, sample_2], Original ATen: [aten.randn, aten.mul, aten.add, aten.clamp]
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_clamp_mul_randn_34.run(buf27, buf527, buf528, buf529, buf532, 7, 46848, stream=stream0)
        buf534 = buf473; del buf473  # reuse
        buf547 = buf413; del buf413  # reuse
        # Topologically Sorted Source Nodes: [z_17, z_18], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_19.run(buf10, buf11, buf12, buf533, buf534, buf547, 4210688, stream=stream0)
        del buf531
        del buf532
        buf535 = buf427; del buf427  # reuse
        # Topologically Sorted Source Nodes: [x_100], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf534, buf535, 4227072, stream=stream0)
        buf537 = reinterpret_tensor(buf448, (8192, 512), (512, 1), 0); del buf448  # reuse
        # Topologically Sorted Source Nodes: [x_100], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf535, buf536, alpha=1, beta=1, out=buf537)
        del buf536
        buf548 = buf535; del buf535  # reuse
        # Topologically Sorted Source Nodes: [x_104], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf547, buf548, 4227072, stream=stream0)
        buf550 = reinterpret_tensor(buf470, (8192, 512), (512, 1), 0); del buf470  # reuse
        # Topologically Sorted Source Nodes: [x_104], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf548, buf549, alpha=1, beta=1, out=buf550)
        del buf549
        buf554 = reinterpret_tensor(buf550, (16, 512, 512), (262144, 512, 1), 0); del buf550  # reuse
        buf555 = buf554; del buf554  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_66, input_87], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf555, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf556 = reinterpret_tensor(buf510, (8192, 512), (512, 1), 0); del buf510  # reuse
        # Topologically Sorted Source Nodes: [x_105], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf555, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf556)
        buf560 = reinterpret_tensor(buf556, (16, 512, 512), (262144, 512, 1), 0); del buf556  # reuse
        buf561 = buf560; del buf560  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_67, input_88], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf561, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf562 = reinterpret_tensor(buf555, (8192, 512), (512, 1), 0); del buf555  # reuse
        # Topologically Sorted Source Nodes: [x_106], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf561, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf562)
        buf566 = reinterpret_tensor(buf562, (16, 512, 512), (262144, 512, 1), 0); del buf562  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_68], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf566, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf569 = reinterpret_tensor(buf566, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf566  # reuse
        # Topologically Sorted Source Nodes: [x_108], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf569, 524288, 8, stream=stream0)
        buf580 = buf547; del buf547  # reuse
        buf593 = buf534; del buf534  # reuse
        # Topologically Sorted Source Nodes: [z_19, z_20], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_24.run(buf569, buf533, buf580, buf593, 4210688, stream=stream0)
        buf570 = reinterpret_tensor(buf561, (8192, 512), (512, 1), 0); del buf561  # reuse
        # Topologically Sorted Source Nodes: [x_109], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf569, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf570)
        buf581 = buf548; del buf548  # reuse
        # Topologically Sorted Source Nodes: [x_111], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf580, buf581, 4227072, stream=stream0)
        buf583 = reinterpret_tensor(buf569, (8192, 512), (512, 1), 0); del buf569  # reuse
        # Topologically Sorted Source Nodes: [x_111], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf581, buf582, alpha=1, beta=1, out=buf583)
        del buf582
        buf541 = reinterpret_tensor(buf537, (16, 512, 512), (262144, 512, 1), 0); del buf537  # reuse
        buf542 = buf541; del buf541  # reuse
        buf587 = reinterpret_tensor(buf583, (16, 512, 512), (262144, 512, 1), 0); del buf583  # reuse
        buf588 = buf587; del buf587  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_64, input_84, layer_norm_71, input_93], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_25.run(buf542, buf588, arg37_1, arg38_1, 8192, 512, stream=stream0)
        buf594 = buf581; del buf581  # reuse
        # Topologically Sorted Source Nodes: [x_115], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf593, buf594, 4227072, stream=stream0)
        buf596 = reinterpret_tensor(buf500, (8192, 512), (512, 1), 0); del buf500  # reuse
        # Topologically Sorted Source Nodes: [x_115], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf594, buf595, alpha=1, beta=1, out=buf596)
        del buf595
        buf543 = reinterpret_tensor(buf491, (8192, 512), (512, 1), 0); del buf491  # reuse
        # Topologically Sorted Source Nodes: [x_101], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf542, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf543)
        buf589 = reinterpret_tensor(buf542, (8192, 512), (512, 1), 0); del buf542  # reuse
        # Topologically Sorted Source Nodes: [x_112], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf588, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf589)
        buf600 = reinterpret_tensor(buf596, (16, 512, 512), (262144, 512, 1), 0); del buf596  # reuse
        buf601 = buf600; del buf600  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_73, input_96], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf601, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf602 = reinterpret_tensor(buf588, (8192, 512), (512, 1), 0); del buf588  # reuse
        # Topologically Sorted Source Nodes: [x_116], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf601, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf602)
        buf606 = reinterpret_tensor(buf602, (16, 512, 512), (262144, 512, 1), 0); del buf602  # reuse
        buf607 = buf606; del buf606  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_74, input_97], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf607, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf608 = reinterpret_tensor(buf601, (8192, 512), (512, 1), 0); del buf601  # reuse
        # Topologically Sorted Source Nodes: [x_117], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf607, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf608)
        buf612 = reinterpret_tensor(buf608, (16, 512, 512), (262144, 512, 1), 0); del buf608  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_75], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf612, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf615 = reinterpret_tensor(buf612, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf612  # reuse
        # Topologically Sorted Source Nodes: [x_119], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf615, 524288, 8, stream=stream0)
        buf626 = buf593; del buf593  # reuse
        buf639 = buf580; del buf580  # reuse
        # Topologically Sorted Source Nodes: [z_21, z_22], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_26.run(buf615, buf533, buf626, buf639, 4210688, stream=stream0)
        buf616 = reinterpret_tensor(buf607, (8192, 512), (512, 1), 0); del buf607  # reuse
        # Topologically Sorted Source Nodes: [x_120], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf615, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf616)
        buf574 = reinterpret_tensor(buf570, (16, 512, 512), (262144, 512, 1), 0); del buf570  # reuse
        buf575 = buf574; del buf574  # reuse
        buf620 = reinterpret_tensor(buf616, (16, 512, 512), (262144, 512, 1), 0); del buf616  # reuse
        buf621 = buf620; del buf620  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_69, input_90, layer_norm_76, input_99], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_25.run(buf575, buf621, arg47_1, arg48_1, 8192, 512, stream=stream0)
        buf627 = buf594; del buf594  # reuse
        # Topologically Sorted Source Nodes: [x_122], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf626, buf627, 4227072, stream=stream0)
        buf629 = reinterpret_tensor(buf615, (8192, 512), (512, 1), 0); del buf615  # reuse
        # Topologically Sorted Source Nodes: [x_122], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf627, buf628, alpha=1, beta=1, out=buf629)
        del buf628
        buf640 = buf627; del buf627  # reuse
        # Topologically Sorted Source Nodes: [x_126], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf639, buf640, 4227072, stream=stream0)
        buf642 = reinterpret_tensor(buf464, (8192, 512), (512, 1), 0); del buf464  # reuse
        # Topologically Sorted Source Nodes: [x_126], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf640, buf641, alpha=1, beta=1, out=buf642)
        del buf641
        buf576 = reinterpret_tensor(buf434, (8192, 512), (512, 1), 0); del buf434  # reuse
        # Topologically Sorted Source Nodes: [x_110], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf575, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf576)
        buf622 = reinterpret_tensor(buf575, (8192, 512), (512, 1), 0); del buf575  # reuse
        # Topologically Sorted Source Nodes: [x_121], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf621, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf622)
        buf633 = reinterpret_tensor(buf629, (16, 512, 512), (262144, 512, 1), 0); del buf629  # reuse
        buf634 = buf633; del buf633  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_78, input_102], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf634, arg37_1, arg38_1, 8192, 512, stream=stream0)
        buf646 = reinterpret_tensor(buf642, (16, 512, 512), (262144, 512, 1), 0); del buf642  # reuse
        buf647 = buf646; del buf646  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_80, input_105], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf647, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf635 = reinterpret_tensor(buf621, (8192, 512), (512, 1), 0); del buf621  # reuse
        # Topologically Sorted Source Nodes: [x_123], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf634, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf635)
        buf697 = reinterpret_tensor(buf543, (16, 512, 512), (262144, 512, 1), 0); del buf543  # reuse
        buf698 = buf697; del buf697  # reuse
        buf706 = reinterpret_tensor(buf589, (16, 512, 512), (262144, 512, 1), 0); del buf589  # reuse
        buf707 = buf706; del buf706  # reuse
        buf715 = reinterpret_tensor(buf635, (16, 512, 512), (262144, 512, 1), 0); del buf635  # reuse
        buf716 = buf715; del buf715  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_65, layer_norm_72, layer_norm_79, input_85, input_94, input_103], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_27.run(buf698, buf707, buf716, arg41_1, arg42_1, 8192, 512, stream=stream0)
        buf648 = reinterpret_tensor(buf634, (8192, 512), (512, 1), 0); del buf634  # reuse
        # Topologically Sorted Source Nodes: [x_127], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf647, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf648)
        buf699 = buf504; del buf504  # reuse
        # Topologically Sorted Source Nodes: [input_86], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf698, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf699)
        buf708 = buf495; del buf495  # reuse
        # Topologically Sorted Source Nodes: [input_95], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf707, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf708)
        buf717 = buf486; del buf486  # reuse
        # Topologically Sorted Source Nodes: [input_104], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf716, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf717)
        buf652 = reinterpret_tensor(buf648, (16, 512, 512), (262144, 512, 1), 0); del buf648  # reuse
        buf653 = buf652; del buf652  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_81, input_106], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf653, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf654 = reinterpret_tensor(buf716, (8192, 512), (512, 1), 0); del buf716  # reuse
        # Topologically Sorted Source Nodes: [x_128], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf653, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf654)
        buf658 = reinterpret_tensor(buf654, (16, 512, 512), (262144, 512, 1), 0); del buf654  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_82], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf658, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf661 = reinterpret_tensor(buf658, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf658  # reuse
        # Topologically Sorted Source Nodes: [x_130], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf661, 524288, 8, stream=stream0)
        buf662 = reinterpret_tensor(buf653, (8192, 512), (512, 1), 0); del buf653  # reuse
        # Topologically Sorted Source Nodes: [x_131], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf661, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf662)
        buf672 = reinterpret_tensor(buf707, (8192, 512), (512, 1), 0); del buf707  # reuse
        # Topologically Sorted Source Nodes: [x_133], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg10_1, reinterpret_tensor(buf661, (8192, 512), (512, 1), 0), reinterpret_tensor(arg9_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf672)
        buf666 = reinterpret_tensor(buf662, (16, 512, 512), (262144, 512, 1), 0); del buf662  # reuse
        buf667 = buf666; del buf666  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_83, input_108], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf667, arg47_1, arg48_1, 8192, 512, stream=stream0)
        buf676 = reinterpret_tensor(buf672, (16, 512, 512), (262144, 512, 1), 0); del buf672  # reuse
        buf677 = buf676; del buf676  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_85, input_111], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf677, arg11_1, arg12_1, 8192, 512, stream=stream0)
        buf668 = reinterpret_tensor(buf698, (8192, 512), (512, 1), 0); del buf698  # reuse
        # Topologically Sorted Source Nodes: [x_132], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf667, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf668)
        buf703 = reinterpret_tensor(buf576, (16, 512, 512), (262144, 512, 1), 0); del buf576  # reuse
        buf704 = buf703; del buf703  # reuse
        buf712 = reinterpret_tensor(buf622, (16, 512, 512), (262144, 512, 1), 0); del buf622  # reuse
        buf713 = buf712; del buf712  # reuse
        buf722 = reinterpret_tensor(buf668, (16, 512, 512), (262144, 512, 1), 0); del buf668  # reuse
        buf723 = buf722; del buf722  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_70, layer_norm_77, layer_norm_84, input_91, input_100, input_109], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_27.run(buf704, buf713, buf723, arg51_1, arg52_1, 8192, 512, stream=stream0)
        buf678 = reinterpret_tensor(buf667, (8192, 512), (512, 1), 0); del buf667  # reuse
        # Topologically Sorted Source Nodes: [x_134], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg14_1, reinterpret_tensor(buf677, (8192, 512), (512, 1), 0), reinterpret_tensor(arg13_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf678)
        buf705 = reinterpret_tensor(buf521, (8192, 1), (1, 1), 0); del buf521  # reuse
        # Topologically Sorted Source Nodes: [input_92], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf704, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf705)
        buf714 = reinterpret_tensor(buf520, (8192, 1), (1, 1), 0); del buf520  # reuse
        # Topologically Sorted Source Nodes: [input_101], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf713, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf714)
        buf724 = buf501; del buf501  # reuse
        # Topologically Sorted Source Nodes: [input_110], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf723, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf724)
        buf682 = reinterpret_tensor(buf678, (16, 512, 512), (262144, 512, 1), 0); del buf678  # reuse
        buf683 = buf682; del buf682  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_86, input_112], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf683, arg15_1, arg16_1, 8192, 512, stream=stream0)
        buf684 = buf471; del buf471  # reuse
        # Topologically Sorted Source Nodes: [input_113], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf683, (8192, 512), (512, 1), 0), reinterpret_tensor(arg17_1, (512, 4), (1, 512), 0), out=buf684)
        buf686 = buf639; del buf639  # reuse
        # Topologically Sorted Source Nodes: [z_23], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_28.run(buf661, buf684, arg18_1, buf685, arg19_1, arg20_1, buf686, 4210688, stream=stream0)
        buf687 = reinterpret_tensor(buf513, (5, 8192, 512), (4194304, 512, 1), 0); del buf513  # reuse
        # Topologically Sorted Source Nodes: [x_135], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf686, (5, 8192, 514), (0, 514, 1), 0), reinterpret_tensor(arg55_1, (5, 514, 512), (263168, 1, 514), 0), out=buf687)
        buf691 = reinterpret_tensor(buf687, (5, 16, 512, 512), (4194304, 262144, 512, 1), 0); del buf687  # reuse
        buf692 = buf691; del buf691  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_87, input_114], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mish_mul_native_layer_norm_29.run(buf692, arg56_1, arg57_1, arg58_1, 40960, 512, stream=stream0)
        buf693 = reinterpret_tensor(buf479, (5, 8192, 512), (4194304, 512, 1), 0); del buf479  # reuse
        # Topologically Sorted Source Nodes: [x_137], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf692, (5, 8192, 512), (4194304, 512, 1), 0), reinterpret_tensor(arg59_1, (5, 512, 512), (262144, 1, 512), 0), out=buf693)
        buf725 = reinterpret_tensor(buf693, (5, 16, 512, 512), (4194304, 262144, 512, 1), 0); del buf693  # reuse
        buf726 = buf725; del buf725  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_88, input_115], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mish_mul_native_layer_norm_29.run(buf726, arg60_1, arg61_1, arg62_1, 40960, 512, stream=stream0)
        buf727 = buf514; del buf514  # reuse
        # Topologically Sorted Source Nodes: [input_116], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf726, (5, 8192, 512), (4194304, 512, 1), 0), reinterpret_tensor(arg63_1, (5, 512, 101), (51712, 1, 512), 0), out=buf727)
        buf730 = reinterpret_tensor(buf685, (2, 16, 512, 1), (8192, 512, 1, 16384), 0); del buf685  # reuse
        buf732 = buf730; del buf730  # reuse
        # Topologically Sorted Source Nodes: [x_138, dreg_bins_11, mul_90, x_139], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum]
        stream0 = get_raw_stream(0)
        triton_red_fused__softmax_linspace_mul_sum_30.run(buf732, buf729, arg64_1, buf727, 16384, 101, stream=stream0)
        del buf729
        buf700 = reinterpret_tensor(buf492, (16, 512, 1), (512, 1, 8192), 0); del buf492  # reuse
        buf702 = buf700; del buf700  # reuse
        buf721 = buf702; del buf702  # reuse
        buf733 = reinterpret_tensor(buf724, (16, 512, 1), (512, 1, 8192), 0); del buf724  # reuse
        buf734 = reinterpret_tensor(buf721, (16, 512), (512, 1), 0); del buf721  # reuse
        # Topologically Sorted Source Nodes: [x_102, dreg_bins_8, mul_71, x_103, sign_8, abs_9, exp_15, sub_40, mul_74, G_6, sigmoid_6, gt_6, add_45, termination_9, sub_43, mul_77, x_113, dreg_bins_9, mul_75, x_114, sign_9, abs_10, exp_16, sub_42, reward_7, mul_78, G_7, sigmoid_7, gt_7, float_8, add_47, termination_10, sub_45, mul_81, x_124, dreg_bins_10, mul_79, x_125, sign_10, abs_11, exp_17, sub_44, reward_8, mul_82, G_8, sigmoid_8, gt_8, float_9, add_49, termination_11, sub_50, mul_89, sign_11, abs_12, exp_19, sub_51, Q_2, sum_35, truediv_14, mul_92, value_50], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum, aten.sign, aten.abs, aten.exp, aten.sub, aten.add, aten.sigmoid, aten.gt, aten.clamp, aten.rsub, aten._to_copy, aten.div, aten.nan_to_num]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_31.run(buf734, buf733, buf699, buf708, buf717, buf705, arg54_1, buf714, buf732, 8192, 101, stream=stream0)
        del buf732
        # Topologically Sorted Source Nodes: [topk_2], Original ATen: [aten.topk]
        buf735 = torch.ops.aten.topk.default(buf734, 64, 1)
        buf737 = buf735[1]
        assert_size_stride(buf737, (16, 64), (64, 1))
        del buf735
        buf738 = reinterpret_tensor(buf528, (16, 1), (1, 16), 0); del buf528  # reuse
        buf739 = buf526; del buf526  # reuse
        buf741 = reinterpret_tensor(buf525, (1, 16, 1), (16, 1, 16), 0); del buf525  # reuse
        # Topologically Sorted Source Nodes: [elite_value_2, amax_2, sub_52, mul_93, score_4, sum_36, sum_37], Original ATen: [aten.gather, aten.amax, aten.sub, aten.mul, aten.exp, aten.sum]
        stream0 = get_raw_stream(0)
        triton_per_fused_amax_exp_gather_mul_sub_sum_32.run(buf737, buf734, buf738, buf739, buf741, 16, 64, stream=stream0)
        buf740 = buf529; del buf529  # reuse
        buf742 = buf527; del buf527  # reuse
        # Topologically Sorted Source Nodes: [elite_actions_2, mul_94, sum_38, sub_53, pow_15, mul_95, sum_39], Original ATen: [aten.gather, aten.mul, aten.sum, aten.sub, aten.pow]
        stream0 = get_raw_stream(0)
        triton_per_fused_gather_mul_pow_sub_sum_33.run(buf737, buf734, buf738, buf739, buf533, buf741, buf740, buf742, 96, 64, stream=stream0)
        del buf533
        del buf737
        buf745 = reinterpret_tensor(buf746, (3, 16, 488, 2), (16384, 1024, 2, 1), 48)  # alias
        # Topologically Sorted Source Nodes: [noise_3, mul_96, add_57, sample_3], Original ATen: [aten.randn, aten.mul, aten.add, aten.clamp]
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_clamp_mul_randn_34.run(buf27, buf740, buf741, buf742, buf745, 9, 46848, stream=stream0)
        buf747 = buf686; del buf686  # reuse
        buf760 = buf626; del buf626  # reuse
        # Topologically Sorted Source Nodes: [z_24, z_25], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_19.run(buf10, buf11, buf12, buf746, buf747, buf760, 4210688, stream=stream0)
        del buf744
        del buf745
        buf748 = buf640; del buf640  # reuse
        # Topologically Sorted Source Nodes: [x_140], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf747, buf748, 4227072, stream=stream0)
        buf750 = reinterpret_tensor(buf661, (8192, 512), (512, 1), 0); del buf661  # reuse
        # Topologically Sorted Source Nodes: [x_140], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf748, buf749, alpha=1, beta=1, out=buf750)
        del buf749
        buf761 = buf748; del buf748  # reuse
        # Topologically Sorted Source Nodes: [x_144], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf760, buf761, 4227072, stream=stream0)
        buf763 = reinterpret_tensor(buf683, (8192, 512), (512, 1), 0); del buf683  # reuse
        # Topologically Sorted Source Nodes: [x_144], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf761, buf762, alpha=1, beta=1, out=buf763)
        del buf762
        buf767 = reinterpret_tensor(buf763, (16, 512, 512), (262144, 512, 1), 0); del buf763  # reuse
        buf768 = buf767; del buf767  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_91, input_120], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf768, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf769 = reinterpret_tensor(buf723, (8192, 512), (512, 1), 0); del buf723  # reuse
        # Topologically Sorted Source Nodes: [x_145], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf768, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf769)
        buf773 = reinterpret_tensor(buf769, (16, 512, 512), (262144, 512, 1), 0); del buf769  # reuse
        buf774 = buf773; del buf773  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_92, input_121], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf774, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf775 = reinterpret_tensor(buf768, (8192, 512), (512, 1), 0); del buf768  # reuse
        # Topologically Sorted Source Nodes: [x_146], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf774, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf775)
        buf779 = reinterpret_tensor(buf775, (16, 512, 512), (262144, 512, 1), 0); del buf775  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_93], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf779, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf782 = reinterpret_tensor(buf779, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf779  # reuse
        # Topologically Sorted Source Nodes: [x_148], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf782, 524288, 8, stream=stream0)
        buf793 = buf760; del buf760  # reuse
        buf806 = buf747; del buf747  # reuse
        # Topologically Sorted Source Nodes: [z_26, z_27], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_24.run(buf782, buf746, buf793, buf806, 4210688, stream=stream0)
        buf783 = reinterpret_tensor(buf774, (8192, 512), (512, 1), 0); del buf774  # reuse
        # Topologically Sorted Source Nodes: [x_149], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf782, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf783)
        buf794 = buf761; del buf761  # reuse
        # Topologically Sorted Source Nodes: [x_151], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf793, buf794, 4227072, stream=stream0)
        buf796 = reinterpret_tensor(buf782, (8192, 512), (512, 1), 0); del buf782  # reuse
        # Topologically Sorted Source Nodes: [x_151], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf794, buf795, alpha=1, beta=1, out=buf796)
        del buf795
        buf754 = reinterpret_tensor(buf750, (16, 512, 512), (262144, 512, 1), 0); del buf750  # reuse
        buf755 = buf754; del buf754  # reuse
        buf800 = reinterpret_tensor(buf796, (16, 512, 512), (262144, 512, 1), 0); del buf796  # reuse
        buf801 = buf800; del buf800  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_89, input_117, layer_norm_96, input_126], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_25.run(buf755, buf801, arg37_1, arg38_1, 8192, 512, stream=stream0)
        buf807 = buf794; del buf794  # reuse
        # Topologically Sorted Source Nodes: [x_155], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf806, buf807, 4227072, stream=stream0)
        buf809 = reinterpret_tensor(buf713, (8192, 512), (512, 1), 0); del buf713  # reuse
        # Topologically Sorted Source Nodes: [x_155], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf807, buf808, alpha=1, beta=1, out=buf809)
        del buf808
        buf756 = reinterpret_tensor(buf704, (8192, 512), (512, 1), 0); del buf704  # reuse
        # Topologically Sorted Source Nodes: [x_141], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf755, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf756)
        buf802 = reinterpret_tensor(buf755, (8192, 512), (512, 1), 0); del buf755  # reuse
        # Topologically Sorted Source Nodes: [x_152], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf801, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf802)
        buf813 = reinterpret_tensor(buf809, (16, 512, 512), (262144, 512, 1), 0); del buf809  # reuse
        buf814 = buf813; del buf813  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_98, input_129], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf814, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf815 = reinterpret_tensor(buf801, (8192, 512), (512, 1), 0); del buf801  # reuse
        # Topologically Sorted Source Nodes: [x_156], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf814, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf815)
        buf819 = reinterpret_tensor(buf815, (16, 512, 512), (262144, 512, 1), 0); del buf815  # reuse
        buf820 = buf819; del buf819  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_99, input_130], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf820, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf821 = reinterpret_tensor(buf814, (8192, 512), (512, 1), 0); del buf814  # reuse
        # Topologically Sorted Source Nodes: [x_157], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf820, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf821)
        buf825 = reinterpret_tensor(buf821, (16, 512, 512), (262144, 512, 1), 0); del buf821  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_100], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf825, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf828 = reinterpret_tensor(buf825, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf825  # reuse
        # Topologically Sorted Source Nodes: [x_159], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf828, 524288, 8, stream=stream0)
        buf839 = buf806; del buf806  # reuse
        buf852 = buf793; del buf793  # reuse
        # Topologically Sorted Source Nodes: [z_28, z_29], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_26.run(buf828, buf746, buf839, buf852, 4210688, stream=stream0)
        buf829 = reinterpret_tensor(buf820, (8192, 512), (512, 1), 0); del buf820  # reuse
        # Topologically Sorted Source Nodes: [x_160], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf828, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf829)
        buf787 = reinterpret_tensor(buf783, (16, 512, 512), (262144, 512, 1), 0); del buf783  # reuse
        buf788 = buf787; del buf787  # reuse
        buf833 = reinterpret_tensor(buf829, (16, 512, 512), (262144, 512, 1), 0); del buf829  # reuse
        buf834 = buf833; del buf833  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_94, input_123, layer_norm_101, input_132], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_25.run(buf788, buf834, arg47_1, arg48_1, 8192, 512, stream=stream0)
        buf840 = buf807; del buf807  # reuse
        # Topologically Sorted Source Nodes: [x_162], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf839, buf840, 4227072, stream=stream0)
        buf842 = reinterpret_tensor(buf828, (8192, 512), (512, 1), 0); del buf828  # reuse
        # Topologically Sorted Source Nodes: [x_162], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf840, buf841, alpha=1, beta=1, out=buf842)
        del buf841
        buf853 = buf840; del buf840  # reuse
        # Topologically Sorted Source Nodes: [x_166], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf852, buf853, 4227072, stream=stream0)
        buf855 = reinterpret_tensor(buf677, (8192, 512), (512, 1), 0); del buf677  # reuse
        # Topologically Sorted Source Nodes: [x_166], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf853, buf854, alpha=1, beta=1, out=buf855)
        del buf854
        buf789 = reinterpret_tensor(buf647, (8192, 512), (512, 1), 0); del buf647  # reuse
        # Topologically Sorted Source Nodes: [x_150], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf788, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf789)
        buf835 = reinterpret_tensor(buf788, (8192, 512), (512, 1), 0); del buf788  # reuse
        # Topologically Sorted Source Nodes: [x_161], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf834, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf835)
        buf846 = reinterpret_tensor(buf842, (16, 512, 512), (262144, 512, 1), 0); del buf842  # reuse
        buf847 = buf846; del buf846  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_103, input_135], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf847, arg37_1, arg38_1, 8192, 512, stream=stream0)
        buf859 = reinterpret_tensor(buf855, (16, 512, 512), (262144, 512, 1), 0); del buf855  # reuse
        buf860 = buf859; del buf859  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_105, input_138], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf860, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf848 = reinterpret_tensor(buf834, (8192, 512), (512, 1), 0); del buf834  # reuse
        # Topologically Sorted Source Nodes: [x_163], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf847, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf848)
        buf910 = reinterpret_tensor(buf756, (16, 512, 512), (262144, 512, 1), 0); del buf756  # reuse
        buf911 = buf910; del buf910  # reuse
        buf919 = reinterpret_tensor(buf802, (16, 512, 512), (262144, 512, 1), 0); del buf802  # reuse
        buf920 = buf919; del buf919  # reuse
        buf928 = reinterpret_tensor(buf848, (16, 512, 512), (262144, 512, 1), 0); del buf848  # reuse
        buf929 = buf928; del buf928  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_90, layer_norm_97, layer_norm_104, input_118, input_127, input_136], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_27.run(buf911, buf920, buf929, arg41_1, arg42_1, 8192, 512, stream=stream0)
        buf861 = reinterpret_tensor(buf847, (8192, 512), (512, 1), 0); del buf847  # reuse
        # Topologically Sorted Source Nodes: [x_167], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf860, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf861)
        buf912 = buf717; del buf717  # reuse
        # Topologically Sorted Source Nodes: [input_119], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf911, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf912)
        buf921 = buf708; del buf708  # reuse
        # Topologically Sorted Source Nodes: [input_128], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf920, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf921)
        buf930 = buf699; del buf699  # reuse
        # Topologically Sorted Source Nodes: [input_137], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf929, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf930)
        buf865 = reinterpret_tensor(buf861, (16, 512, 512), (262144, 512, 1), 0); del buf861  # reuse
        buf866 = buf865; del buf865  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_106, input_139], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf866, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf867 = reinterpret_tensor(buf929, (8192, 512), (512, 1), 0); del buf929  # reuse
        # Topologically Sorted Source Nodes: [x_168], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf866, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf867)
        buf871 = reinterpret_tensor(buf867, (16, 512, 512), (262144, 512, 1), 0); del buf867  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_107], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf871, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf874 = reinterpret_tensor(buf871, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf871  # reuse
        # Topologically Sorted Source Nodes: [x_170], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf874, 524288, 8, stream=stream0)
        buf875 = reinterpret_tensor(buf866, (8192, 512), (512, 1), 0); del buf866  # reuse
        # Topologically Sorted Source Nodes: [x_171], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf874, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf875)
        buf885 = reinterpret_tensor(buf920, (8192, 512), (512, 1), 0); del buf920  # reuse
        # Topologically Sorted Source Nodes: [x_173], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg10_1, reinterpret_tensor(buf874, (8192, 512), (512, 1), 0), reinterpret_tensor(arg9_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf885)
        buf879 = reinterpret_tensor(buf875, (16, 512, 512), (262144, 512, 1), 0); del buf875  # reuse
        buf880 = buf879; del buf879  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_108, input_141], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf880, arg47_1, arg48_1, 8192, 512, stream=stream0)
        buf889 = reinterpret_tensor(buf885, (16, 512, 512), (262144, 512, 1), 0); del buf885  # reuse
        buf890 = buf889; del buf889  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_110, input_144], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf890, arg11_1, arg12_1, 8192, 512, stream=stream0)
        buf881 = reinterpret_tensor(buf911, (8192, 512), (512, 1), 0); del buf911  # reuse
        # Topologically Sorted Source Nodes: [x_172], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf880, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf881)
        buf916 = reinterpret_tensor(buf789, (16, 512, 512), (262144, 512, 1), 0); del buf789  # reuse
        buf917 = buf916; del buf916  # reuse
        buf925 = reinterpret_tensor(buf835, (16, 512, 512), (262144, 512, 1), 0); del buf835  # reuse
        buf926 = buf925; del buf925  # reuse
        buf935 = reinterpret_tensor(buf881, (16, 512, 512), (262144, 512, 1), 0); del buf881  # reuse
        buf936 = buf935; del buf935  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_95, layer_norm_102, layer_norm_109, input_124, input_133, input_142], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_27.run(buf917, buf926, buf936, arg51_1, arg52_1, 8192, 512, stream=stream0)
        buf891 = reinterpret_tensor(buf880, (8192, 512), (512, 1), 0); del buf880  # reuse
        # Topologically Sorted Source Nodes: [x_174], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg14_1, reinterpret_tensor(buf890, (8192, 512), (512, 1), 0), reinterpret_tensor(arg13_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf891)
        buf918 = reinterpret_tensor(buf734, (8192, 1), (1, 1), 0); del buf734  # reuse
        # Topologically Sorted Source Nodes: [input_125], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf917, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf918)
        buf927 = reinterpret_tensor(buf733, (8192, 1), (1, 1), 0); del buf733  # reuse
        # Topologically Sorted Source Nodes: [input_134], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf926, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf927)
        buf937 = buf714; del buf714  # reuse
        # Topologically Sorted Source Nodes: [input_143], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf936, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf937)
        buf895 = reinterpret_tensor(buf891, (16, 512, 512), (262144, 512, 1), 0); del buf891  # reuse
        buf896 = buf895; del buf895  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_111, input_145], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf896, arg15_1, arg16_1, 8192, 512, stream=stream0)
        buf897 = buf684; del buf684  # reuse
        # Topologically Sorted Source Nodes: [input_146], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf896, (8192, 512), (512, 1), 0), reinterpret_tensor(arg17_1, (512, 4), (1, 512), 0), out=buf897)
        buf899 = buf852; del buf852  # reuse
        # Topologically Sorted Source Nodes: [z_30], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_28.run(buf874, buf897, arg18_1, buf898, arg19_1, arg20_1, buf899, 4210688, stream=stream0)
        buf900 = reinterpret_tensor(buf726, (5, 8192, 512), (4194304, 512, 1), 0); del buf726  # reuse
        # Topologically Sorted Source Nodes: [x_175], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf899, (5, 8192, 514), (0, 514, 1), 0), reinterpret_tensor(arg55_1, (5, 514, 512), (263168, 1, 514), 0), out=buf900)
        buf904 = reinterpret_tensor(buf900, (5, 16, 512, 512), (4194304, 262144, 512, 1), 0); del buf900  # reuse
        buf905 = buf904; del buf904  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_112, input_147], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mish_mul_native_layer_norm_29.run(buf905, arg56_1, arg57_1, arg58_1, 40960, 512, stream=stream0)
        buf906 = reinterpret_tensor(buf692, (5, 8192, 512), (4194304, 512, 1), 0); del buf692  # reuse
        # Topologically Sorted Source Nodes: [x_177], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf905, (5, 8192, 512), (4194304, 512, 1), 0), reinterpret_tensor(arg59_1, (5, 512, 512), (262144, 1, 512), 0), out=buf906)
        buf938 = reinterpret_tensor(buf906, (5, 16, 512, 512), (4194304, 262144, 512, 1), 0); del buf906  # reuse
        buf939 = buf938; del buf938  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_113, input_148], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mish_mul_native_layer_norm_29.run(buf939, arg60_1, arg61_1, arg62_1, 40960, 512, stream=stream0)
        buf940 = buf727; del buf727  # reuse
        # Topologically Sorted Source Nodes: [input_149], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf939, (5, 8192, 512), (4194304, 512, 1), 0), reinterpret_tensor(arg63_1, (5, 512, 101), (51712, 1, 512), 0), out=buf940)
        buf943 = reinterpret_tensor(buf898, (2, 16, 512, 1), (8192, 512, 1, 16384), 0); del buf898  # reuse
        buf945 = buf943; del buf943  # reuse
        # Topologically Sorted Source Nodes: [x_178, dreg_bins_15, mul_116, x_179], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum]
        stream0 = get_raw_stream(0)
        triton_red_fused__softmax_linspace_mul_sum_30.run(buf945, buf942, arg64_1, buf940, 16384, 101, stream=stream0)
        del buf942
        buf913 = reinterpret_tensor(buf705, (16, 512, 1), (512, 1, 8192), 0); del buf705  # reuse
        buf915 = buf913; del buf913  # reuse
        buf934 = buf915; del buf915  # reuse
        buf946 = reinterpret_tensor(buf937, (16, 512, 1), (512, 1, 8192), 0); del buf937  # reuse
        buf947 = reinterpret_tensor(buf934, (16, 512), (512, 1), 0); del buf934  # reuse
        # Topologically Sorted Source Nodes: [x_142, dreg_bins_12, mul_97, x_143, sign_12, abs_13, exp_21, sub_54, mul_100, G_9, sigmoid_9, gt_9, add_59, termination_13, sub_57, mul_103, x_153, dreg_bins_13, mul_101, x_154, sign_13, abs_14, exp_22, sub_56, reward_10, mul_104, G_10, sigmoid_10, gt_10, float_11, add_61, termination_14, sub_59, mul_107, x_164, dreg_bins_14, mul_105, x_165, sign_14, abs_15, exp_23, sub_58, reward_11, mul_108, G_11, sigmoid_11, gt_11, float_12, add_63, termination_15, sub_64, mul_115, sign_15, abs_16, exp_25, sub_65, Q_3, sum_46, truediv_19, mul_118, value_64], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum, aten.sign, aten.abs, aten.exp, aten.sub, aten.add, aten.sigmoid, aten.gt, aten.clamp, aten.rsub, aten._to_copy, aten.div, aten.nan_to_num]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_31.run(buf947, buf946, buf912, buf921, buf930, buf918, arg54_1, buf927, buf945, 8192, 101, stream=stream0)
        del buf945
        # Topologically Sorted Source Nodes: [topk_3], Original ATen: [aten.topk]
        buf948 = torch.ops.aten.topk.default(buf947, 64, 1)
        buf950 = buf948[1]
        assert_size_stride(buf950, (16, 64), (64, 1))
        del buf948
        buf951 = reinterpret_tensor(buf741, (16, 1), (1, 16), 0); del buf741  # reuse
        buf952 = buf739; del buf739  # reuse
        buf954 = reinterpret_tensor(buf738, (1, 16, 1), (16, 1, 16), 0); del buf738  # reuse
        # Topologically Sorted Source Nodes: [elite_value_3, amax_3, sub_66, mul_119, score_6, sum_47, sum_48], Original ATen: [aten.gather, aten.amax, aten.sub, aten.mul, aten.exp, aten.sum]
        stream0 = get_raw_stream(0)
        triton_per_fused_amax_exp_gather_mul_sub_sum_32.run(buf950, buf947, buf951, buf952, buf954, 16, 64, stream=stream0)
        buf953 = buf742; del buf742  # reuse
        buf955 = buf740; del buf740  # reuse
        # Topologically Sorted Source Nodes: [elite_actions_3, mul_120, sum_49, sub_67, pow_18, mul_121, sum_50], Original ATen: [aten.gather, aten.mul, aten.sum, aten.sub, aten.pow]
        stream0 = get_raw_stream(0)
        triton_per_fused_gather_mul_pow_sub_sum_33.run(buf950, buf947, buf951, buf952, buf746, buf954, buf953, buf955, 96, 64, stream=stream0)
        del buf746
        del buf950
        buf958 = reinterpret_tensor(buf959, (3, 16, 488, 2), (16384, 1024, 2, 1), 48)  # alias
        # Topologically Sorted Source Nodes: [noise_4, mul_122, add_71, sample_4], Original ATen: [aten.randn, aten.mul, aten.add, aten.clamp]
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_clamp_mul_randn_34.run(buf27, buf953, buf954, buf955, buf958, 11, 46848, stream=stream0)
        buf960 = buf899; del buf899  # reuse
        buf973 = buf839; del buf839  # reuse
        # Topologically Sorted Source Nodes: [z_31, z_32], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_19.run(buf10, buf11, buf12, buf959, buf960, buf973, 4210688, stream=stream0)
        del buf957
        del buf958
        buf961 = buf853; del buf853  # reuse
        # Topologically Sorted Source Nodes: [x_180], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf960, buf961, 4227072, stream=stream0)
        buf963 = reinterpret_tensor(buf874, (8192, 512), (512, 1), 0); del buf874  # reuse
        # Topologically Sorted Source Nodes: [x_180], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf961, buf962, alpha=1, beta=1, out=buf963)
        del buf962
        buf974 = buf961; del buf961  # reuse
        # Topologically Sorted Source Nodes: [x_184], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf973, buf974, 4227072, stream=stream0)
        buf976 = reinterpret_tensor(buf896, (8192, 512), (512, 1), 0); del buf896  # reuse
        # Topologically Sorted Source Nodes: [x_184], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf974, buf975, alpha=1, beta=1, out=buf976)
        del buf975
        buf980 = reinterpret_tensor(buf976, (16, 512, 512), (262144, 512, 1), 0); del buf976  # reuse
        buf981 = buf980; del buf980  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_116, input_153], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf981, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf982 = reinterpret_tensor(buf936, (8192, 512), (512, 1), 0); del buf936  # reuse
        # Topologically Sorted Source Nodes: [x_185], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf981, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf982)
        buf986 = reinterpret_tensor(buf982, (16, 512, 512), (262144, 512, 1), 0); del buf982  # reuse
        buf987 = buf986; del buf986  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_117, input_154], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf987, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf988 = reinterpret_tensor(buf981, (8192, 512), (512, 1), 0); del buf981  # reuse
        # Topologically Sorted Source Nodes: [x_186], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf987, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf988)
        buf992 = reinterpret_tensor(buf988, (16, 512, 512), (262144, 512, 1), 0); del buf988  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_118], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf992, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf995 = reinterpret_tensor(buf992, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf992  # reuse
        # Topologically Sorted Source Nodes: [x_188], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf995, 524288, 8, stream=stream0)
        buf1006 = buf973; del buf973  # reuse
        buf1019 = buf960; del buf960  # reuse
        # Topologically Sorted Source Nodes: [z_33, z_34], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_24.run(buf995, buf959, buf1006, buf1019, 4210688, stream=stream0)
        buf996 = reinterpret_tensor(buf987, (8192, 512), (512, 1), 0); del buf987  # reuse
        # Topologically Sorted Source Nodes: [x_189], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf995, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf996)
        buf1007 = buf974; del buf974  # reuse
        # Topologically Sorted Source Nodes: [x_191], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf1006, buf1007, 4227072, stream=stream0)
        buf1009 = reinterpret_tensor(buf995, (8192, 512), (512, 1), 0); del buf995  # reuse
        # Topologically Sorted Source Nodes: [x_191], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf1007, buf1008, alpha=1, beta=1, out=buf1009)
        del buf1008
        buf967 = reinterpret_tensor(buf963, (16, 512, 512), (262144, 512, 1), 0); del buf963  # reuse
        buf968 = buf967; del buf967  # reuse
        buf1013 = reinterpret_tensor(buf1009, (16, 512, 512), (262144, 512, 1), 0); del buf1009  # reuse
        buf1014 = buf1013; del buf1013  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_114, input_150, layer_norm_121, input_159], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_25.run(buf968, buf1014, arg37_1, arg38_1, 8192, 512, stream=stream0)
        buf1020 = buf1007; del buf1007  # reuse
        # Topologically Sorted Source Nodes: [x_195], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf1019, buf1020, 4227072, stream=stream0)
        buf1022 = reinterpret_tensor(buf926, (8192, 512), (512, 1), 0); del buf926  # reuse
        # Topologically Sorted Source Nodes: [x_195], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf1020, buf1021, alpha=1, beta=1, out=buf1022)
        del buf1021
        buf969 = reinterpret_tensor(buf917, (8192, 512), (512, 1), 0); del buf917  # reuse
        # Topologically Sorted Source Nodes: [x_181], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf968, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf969)
        buf1015 = reinterpret_tensor(buf968, (8192, 512), (512, 1), 0); del buf968  # reuse
        # Topologically Sorted Source Nodes: [x_192], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf1014, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1015)
        buf1026 = reinterpret_tensor(buf1022, (16, 512, 512), (262144, 512, 1), 0); del buf1022  # reuse
        buf1027 = buf1026; del buf1026  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_123, input_162], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1027, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf1028 = reinterpret_tensor(buf1014, (8192, 512), (512, 1), 0); del buf1014  # reuse
        # Topologically Sorted Source Nodes: [x_196], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf1027, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1028)
        buf1032 = reinterpret_tensor(buf1028, (16, 512, 512), (262144, 512, 1), 0); del buf1028  # reuse
        buf1033 = buf1032; del buf1032  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_124, input_163], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1033, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf1034 = reinterpret_tensor(buf1027, (8192, 512), (512, 1), 0); del buf1027  # reuse
        # Topologically Sorted Source Nodes: [x_197], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf1033, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1034)
        buf1038 = reinterpret_tensor(buf1034, (16, 512, 512), (262144, 512, 1), 0); del buf1034  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_125], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf1038, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf1041 = reinterpret_tensor(buf1038, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf1038  # reuse
        # Topologically Sorted Source Nodes: [x_199], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf1041, 524288, 8, stream=stream0)
        buf1052 = buf1019; del buf1019  # reuse
        buf1065 = buf1006; del buf1006  # reuse
        # Topologically Sorted Source Nodes: [z_35, z_36], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_26.run(buf1041, buf959, buf1052, buf1065, 4210688, stream=stream0)
        buf1042 = reinterpret_tensor(buf1033, (8192, 512), (512, 1), 0); del buf1033  # reuse
        # Topologically Sorted Source Nodes: [x_200], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf1041, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1042)
        buf1000 = reinterpret_tensor(buf996, (16, 512, 512), (262144, 512, 1), 0); del buf996  # reuse
        buf1001 = buf1000; del buf1000  # reuse
        buf1046 = reinterpret_tensor(buf1042, (16, 512, 512), (262144, 512, 1), 0); del buf1042  # reuse
        buf1047 = buf1046; del buf1046  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_119, input_156, layer_norm_126, input_165], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_25.run(buf1001, buf1047, arg47_1, arg48_1, 8192, 512, stream=stream0)
        buf1053 = buf1020; del buf1020  # reuse
        # Topologically Sorted Source Nodes: [x_202], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf1052, buf1053, 4227072, stream=stream0)
        buf1055 = reinterpret_tensor(buf1041, (8192, 512), (512, 1), 0); del buf1041  # reuse
        # Topologically Sorted Source Nodes: [x_202], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf1053, buf1054, alpha=1, beta=1, out=buf1055)
        del buf1054
        buf1066 = buf1053; del buf1053  # reuse
        # Topologically Sorted Source Nodes: [x_206], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf1065, buf1066, 4227072, stream=stream0)
        buf1068 = reinterpret_tensor(buf890, (8192, 512), (512, 1), 0); del buf890  # reuse
        # Topologically Sorted Source Nodes: [x_206], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf1066, buf1067, alpha=1, beta=1, out=buf1068)
        del buf1067
        buf1002 = reinterpret_tensor(buf860, (8192, 512), (512, 1), 0); del buf860  # reuse
        # Topologically Sorted Source Nodes: [x_190], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf1001, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1002)
        buf1048 = reinterpret_tensor(buf1001, (8192, 512), (512, 1), 0); del buf1001  # reuse
        # Topologically Sorted Source Nodes: [x_201], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf1047, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1048)
        buf1059 = reinterpret_tensor(buf1055, (16, 512, 512), (262144, 512, 1), 0); del buf1055  # reuse
        buf1060 = buf1059; del buf1059  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_128, input_168], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1060, arg37_1, arg38_1, 8192, 512, stream=stream0)
        buf1072 = reinterpret_tensor(buf1068, (16, 512, 512), (262144, 512, 1), 0); del buf1068  # reuse
        buf1073 = buf1072; del buf1072  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_130, input_171], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1073, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf1061 = reinterpret_tensor(buf1047, (8192, 512), (512, 1), 0); del buf1047  # reuse
        # Topologically Sorted Source Nodes: [x_203], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf1060, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1061)
        buf1123 = reinterpret_tensor(buf969, (16, 512, 512), (262144, 512, 1), 0); del buf969  # reuse
        buf1124 = buf1123; del buf1123  # reuse
        buf1132 = reinterpret_tensor(buf1015, (16, 512, 512), (262144, 512, 1), 0); del buf1015  # reuse
        buf1133 = buf1132; del buf1132  # reuse
        buf1141 = reinterpret_tensor(buf1061, (16, 512, 512), (262144, 512, 1), 0); del buf1061  # reuse
        buf1142 = buf1141; del buf1141  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_115, layer_norm_122, layer_norm_129, input_151, input_160, input_169], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_27.run(buf1124, buf1133, buf1142, arg41_1, arg42_1, 8192, 512, stream=stream0)
        buf1074 = reinterpret_tensor(buf1060, (8192, 512), (512, 1), 0); del buf1060  # reuse
        # Topologically Sorted Source Nodes: [x_207], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf1073, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1074)
        buf1125 = buf930; del buf930  # reuse
        # Topologically Sorted Source Nodes: [input_152], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf1124, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf1125)
        buf1134 = buf921; del buf921  # reuse
        # Topologically Sorted Source Nodes: [input_161], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf1133, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf1134)
        buf1143 = buf912; del buf912  # reuse
        # Topologically Sorted Source Nodes: [input_170], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf1142, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf1143)
        buf1078 = reinterpret_tensor(buf1074, (16, 512, 512), (262144, 512, 1), 0); del buf1074  # reuse
        buf1079 = buf1078; del buf1078  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_131, input_172], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1079, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf1080 = reinterpret_tensor(buf1142, (8192, 512), (512, 1), 0); del buf1142  # reuse
        # Topologically Sorted Source Nodes: [x_208], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf1079, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1080)
        buf1084 = reinterpret_tensor(buf1080, (16, 512, 512), (262144, 512, 1), 0); del buf1080  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_132], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf1084, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf1087 = reinterpret_tensor(buf1084, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf1084  # reuse
        # Topologically Sorted Source Nodes: [x_210], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf1087, 524288, 8, stream=stream0)
        buf1088 = reinterpret_tensor(buf1079, (8192, 512), (512, 1), 0); del buf1079  # reuse
        # Topologically Sorted Source Nodes: [x_211], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf1087, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1088)
        buf1098 = reinterpret_tensor(buf1133, (8192, 512), (512, 1), 0); del buf1133  # reuse
        # Topologically Sorted Source Nodes: [x_213], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg10_1, reinterpret_tensor(buf1087, (8192, 512), (512, 1), 0), reinterpret_tensor(arg9_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1098)
        buf1092 = reinterpret_tensor(buf1088, (16, 512, 512), (262144, 512, 1), 0); del buf1088  # reuse
        buf1093 = buf1092; del buf1092  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_133, input_174], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1093, arg47_1, arg48_1, 8192, 512, stream=stream0)
        buf1102 = reinterpret_tensor(buf1098, (16, 512, 512), (262144, 512, 1), 0); del buf1098  # reuse
        buf1103 = buf1102; del buf1102  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_135, input_177], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1103, arg11_1, arg12_1, 8192, 512, stream=stream0)
        buf1094 = reinterpret_tensor(buf1124, (8192, 512), (512, 1), 0); del buf1124  # reuse
        # Topologically Sorted Source Nodes: [x_212], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf1093, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1094)
        buf1129 = reinterpret_tensor(buf1002, (16, 512, 512), (262144, 512, 1), 0); del buf1002  # reuse
        buf1130 = buf1129; del buf1129  # reuse
        buf1138 = reinterpret_tensor(buf1048, (16, 512, 512), (262144, 512, 1), 0); del buf1048  # reuse
        buf1139 = buf1138; del buf1138  # reuse
        buf1148 = reinterpret_tensor(buf1094, (16, 512, 512), (262144, 512, 1), 0); del buf1094  # reuse
        buf1149 = buf1148; del buf1148  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_120, layer_norm_127, layer_norm_134, input_157, input_166, input_175], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_27.run(buf1130, buf1139, buf1149, arg51_1, arg52_1, 8192, 512, stream=stream0)
        buf1104 = reinterpret_tensor(buf1093, (8192, 512), (512, 1), 0); del buf1093  # reuse
        # Topologically Sorted Source Nodes: [x_214], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg14_1, reinterpret_tensor(buf1103, (8192, 512), (512, 1), 0), reinterpret_tensor(arg13_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1104)
        buf1131 = reinterpret_tensor(buf947, (8192, 1), (1, 1), 0); del buf947  # reuse
        # Topologically Sorted Source Nodes: [input_158], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf1130, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf1131)
        buf1140 = reinterpret_tensor(buf946, (8192, 1), (1, 1), 0); del buf946  # reuse
        # Topologically Sorted Source Nodes: [input_167], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf1139, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf1140)
        buf1150 = buf927; del buf927  # reuse
        # Topologically Sorted Source Nodes: [input_176], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf1149, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf1150)
        buf1108 = reinterpret_tensor(buf1104, (16, 512, 512), (262144, 512, 1), 0); del buf1104  # reuse
        buf1109 = buf1108; del buf1108  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_136, input_178], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1109, arg15_1, arg16_1, 8192, 512, stream=stream0)
        buf1110 = buf897; del buf897  # reuse
        # Topologically Sorted Source Nodes: [input_179], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf1109, (8192, 512), (512, 1), 0), reinterpret_tensor(arg17_1, (512, 4), (1, 512), 0), out=buf1110)
        buf1112 = buf1065; del buf1065  # reuse
        # Topologically Sorted Source Nodes: [z_37], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_28.run(buf1087, buf1110, arg18_1, buf1111, arg19_1, arg20_1, buf1112, 4210688, stream=stream0)
        buf1113 = reinterpret_tensor(buf939, (5, 8192, 512), (4194304, 512, 1), 0); del buf939  # reuse
        # Topologically Sorted Source Nodes: [x_215], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf1112, (5, 8192, 514), (0, 514, 1), 0), reinterpret_tensor(arg55_1, (5, 514, 512), (263168, 1, 514), 0), out=buf1113)
        buf1117 = reinterpret_tensor(buf1113, (5, 16, 512, 512), (4194304, 262144, 512, 1), 0); del buf1113  # reuse
        buf1118 = buf1117; del buf1117  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_137, input_180], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mish_mul_native_layer_norm_29.run(buf1118, arg56_1, arg57_1, arg58_1, 40960, 512, stream=stream0)
        buf1119 = reinterpret_tensor(buf905, (5, 8192, 512), (4194304, 512, 1), 0); del buf905  # reuse
        # Topologically Sorted Source Nodes: [x_217], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf1118, (5, 8192, 512), (4194304, 512, 1), 0), reinterpret_tensor(arg59_1, (5, 512, 512), (262144, 1, 512), 0), out=buf1119)
        buf1151 = reinterpret_tensor(buf1119, (5, 16, 512, 512), (4194304, 262144, 512, 1), 0); del buf1119  # reuse
        buf1152 = buf1151; del buf1151  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_138, input_181], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mish_mul_native_layer_norm_29.run(buf1152, arg60_1, arg61_1, arg62_1, 40960, 512, stream=stream0)
        buf1153 = buf940; del buf940  # reuse
        # Topologically Sorted Source Nodes: [input_182], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf1152, (5, 8192, 512), (4194304, 512, 1), 0), reinterpret_tensor(arg63_1, (5, 512, 101), (51712, 1, 512), 0), out=buf1153)
        buf1156 = reinterpret_tensor(buf1111, (2, 16, 512, 1), (8192, 512, 1, 16384), 0); del buf1111  # reuse
        buf1158 = buf1156; del buf1156  # reuse
        # Topologically Sorted Source Nodes: [x_218, dreg_bins_19, mul_142, x_219], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum]
        stream0 = get_raw_stream(0)
        triton_red_fused__softmax_linspace_mul_sum_30.run(buf1158, buf1155, arg64_1, buf1153, 16384, 101, stream=stream0)
        del buf1155
        buf1126 = reinterpret_tensor(buf918, (16, 512, 1), (512, 1, 8192), 0); del buf918  # reuse
        buf1128 = buf1126; del buf1126  # reuse
        buf1147 = buf1128; del buf1128  # reuse
        buf1159 = reinterpret_tensor(buf1150, (16, 512, 1), (512, 1, 8192), 0); del buf1150  # reuse
        buf1160 = reinterpret_tensor(buf1147, (16, 512), (512, 1), 0); del buf1147  # reuse
        # Topologically Sorted Source Nodes: [x_182, dreg_bins_16, mul_123, x_183, sign_16, abs_17, exp_27, sub_68, mul_126, G_12, sigmoid_12, gt_12, add_73, termination_17, sub_71, mul_129, x_193, dreg_bins_17, mul_127, x_194, sign_17, abs_18, exp_28, sub_70, reward_13, mul_130, G_13, sigmoid_13, gt_13, float_14, add_75, termination_18, sub_73, mul_133, x_204, dreg_bins_18, mul_131, x_205, sign_18, abs_19, exp_29, sub_72, reward_14, mul_134, G_14, sigmoid_14, gt_14, float_15, add_77, termination_19, sub_78, mul_141, sign_19, abs_20, exp_31, sub_79, Q_4, sum_57, truediv_24, mul_144, value_78], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum, aten.sign, aten.abs, aten.exp, aten.sub, aten.add, aten.sigmoid, aten.gt, aten.clamp, aten.rsub, aten._to_copy, aten.div, aten.nan_to_num]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_31.run(buf1160, buf1159, buf1125, buf1134, buf1143, buf1131, arg54_1, buf1140, buf1158, 8192, 101, stream=stream0)
        del buf1158
        # Topologically Sorted Source Nodes: [topk_4], Original ATen: [aten.topk]
        buf1161 = torch.ops.aten.topk.default(buf1160, 64, 1)
        buf1163 = buf1161[1]
        assert_size_stride(buf1163, (16, 64), (64, 1))
        del buf1161
        buf1164 = reinterpret_tensor(buf954, (16, 1), (1, 16), 0); del buf954  # reuse
        buf1165 = buf952; del buf952  # reuse
        buf1167 = reinterpret_tensor(buf951, (1, 16, 1), (16, 1, 16), 0); del buf951  # reuse
        # Topologically Sorted Source Nodes: [elite_value_4, amax_4, sub_80, mul_145, score_8, sum_58, sum_59], Original ATen: [aten.gather, aten.amax, aten.sub, aten.mul, aten.exp, aten.sum]
        stream0 = get_raw_stream(0)
        triton_per_fused_amax_exp_gather_mul_sub_sum_32.run(buf1163, buf1160, buf1164, buf1165, buf1167, 16, 64, stream=stream0)
        buf1166 = buf955; del buf955  # reuse
        buf1168 = buf953; del buf953  # reuse
        # Topologically Sorted Source Nodes: [elite_actions_4, mul_146, sum_60, sub_81, pow_21, mul_147, sum_61], Original ATen: [aten.gather, aten.mul, aten.sum, aten.sub, aten.pow]
        stream0 = get_raw_stream(0)
        triton_per_fused_gather_mul_pow_sub_sum_33.run(buf1163, buf1160, buf1164, buf1165, buf959, buf1167, buf1166, buf1168, 96, 64, stream=stream0)
        del buf1163
        del buf959
        buf1171 = reinterpret_tensor(buf1172, (3, 16, 488, 2), (16384, 1024, 2, 1), 48)  # alias
        # Topologically Sorted Source Nodes: [noise_5, mul_148, add_85, sample_5], Original ATen: [aten.randn, aten.mul, aten.add, aten.clamp]
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_clamp_mul_randn_34.run(buf27, buf1166, buf1167, buf1168, buf1171, 13, 46848, stream=stream0)
        buf1173 = buf1112; del buf1112  # reuse
        buf1186 = buf1052; del buf1052  # reuse
        # Topologically Sorted Source Nodes: [z_38, z_39], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_19.run(buf10, buf11, buf12, buf1172, buf1173, buf1186, 4210688, stream=stream0)
        del buf11
        del buf1170
        del buf1171
        del buf12
        buf1174 = buf1066; del buf1066  # reuse
        # Topologically Sorted Source Nodes: [x_220], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf1173, buf1174, 4227072, stream=stream0)
        buf1176 = reinterpret_tensor(buf1087, (8192, 512), (512, 1), 0); del buf1087  # reuse
        # Topologically Sorted Source Nodes: [x_220], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf1174, buf1175, alpha=1, beta=1, out=buf1176)
        del buf1175
        buf1187 = buf1174; del buf1174  # reuse
        # Topologically Sorted Source Nodes: [x_224], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf1186, buf1187, 4227072, stream=stream0)
        buf1189 = reinterpret_tensor(buf1109, (8192, 512), (512, 1), 0); del buf1109  # reuse
        # Topologically Sorted Source Nodes: [x_224], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf1187, buf1188, alpha=1, beta=1, out=buf1189)
        del buf1188
        buf1193 = reinterpret_tensor(buf1189, (16, 512, 512), (262144, 512, 1), 0); del buf1189  # reuse
        buf1194 = buf1193; del buf1193  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_141, input_186], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1194, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf1195 = reinterpret_tensor(buf1149, (8192, 512), (512, 1), 0); del buf1149  # reuse
        # Topologically Sorted Source Nodes: [x_225], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf1194, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1195)
        buf1199 = reinterpret_tensor(buf1195, (16, 512, 512), (262144, 512, 1), 0); del buf1195  # reuse
        buf1200 = buf1199; del buf1199  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_142, input_187], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1200, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf1201 = reinterpret_tensor(buf1194, (8192, 512), (512, 1), 0); del buf1194  # reuse
        # Topologically Sorted Source Nodes: [x_226], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf1200, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1201)
        buf1205 = reinterpret_tensor(buf1201, (16, 512, 512), (262144, 512, 1), 0); del buf1201  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_143], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf1205, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf1208 = reinterpret_tensor(buf1205, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf1205  # reuse
        # Topologically Sorted Source Nodes: [x_228], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf1208, 524288, 8, stream=stream0)
        buf1219 = buf1186; del buf1186  # reuse
        buf1232 = buf1173; del buf1173  # reuse
        # Topologically Sorted Source Nodes: [z_40, z_41], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_24.run(buf1208, buf1172, buf1219, buf1232, 4210688, stream=stream0)
        buf1209 = reinterpret_tensor(buf1200, (8192, 512), (512, 1), 0); del buf1200  # reuse
        # Topologically Sorted Source Nodes: [x_229], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf1208, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1209)
        buf1220 = buf1187; del buf1187  # reuse
        # Topologically Sorted Source Nodes: [x_231], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf1219, buf1220, 4227072, stream=stream0)
        buf1222 = reinterpret_tensor(buf1208, (8192, 512), (512, 1), 0); del buf1208  # reuse
        # Topologically Sorted Source Nodes: [x_231], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf1220, buf1221, alpha=1, beta=1, out=buf1222)
        del buf1221
        buf1180 = reinterpret_tensor(buf1176, (16, 512, 512), (262144, 512, 1), 0); del buf1176  # reuse
        buf1181 = buf1180; del buf1180  # reuse
        buf1226 = reinterpret_tensor(buf1222, (16, 512, 512), (262144, 512, 1), 0); del buf1222  # reuse
        buf1227 = buf1226; del buf1226  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_139, input_183, layer_norm_146, input_192], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_25.run(buf1181, buf1227, arg37_1, arg38_1, 8192, 512, stream=stream0)
        buf1233 = buf1220; del buf1220  # reuse
        # Topologically Sorted Source Nodes: [x_235], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf1232, buf1233, 4227072, stream=stream0)
        buf1235 = reinterpret_tensor(buf1139, (8192, 512), (512, 1), 0); del buf1139  # reuse
        # Topologically Sorted Source Nodes: [x_235], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf1233, buf1234, alpha=1, beta=1, out=buf1235)
        del buf1234
        buf1182 = reinterpret_tensor(buf1130, (8192, 512), (512, 1), 0); del buf1130  # reuse
        # Topologically Sorted Source Nodes: [x_221], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf1181, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1182)
        buf1228 = reinterpret_tensor(buf1181, (8192, 512), (512, 1), 0); del buf1181  # reuse
        # Topologically Sorted Source Nodes: [x_232], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf1227, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1228)
        buf1239 = reinterpret_tensor(buf1235, (16, 512, 512), (262144, 512, 1), 0); del buf1235  # reuse
        buf1240 = buf1239; del buf1239  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_148, input_195], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1240, arg23_1, arg24_1, 8192, 512, stream=stream0)
        buf1241 = reinterpret_tensor(buf1227, (8192, 512), (512, 1), 0); del buf1227  # reuse
        # Topologically Sorted Source Nodes: [x_236], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf1240, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1241)
        buf1245 = reinterpret_tensor(buf1241, (16, 512, 512), (262144, 512, 1), 0); del buf1241  # reuse
        buf1246 = buf1245; del buf1245  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_149, input_196], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1246, arg27_1, arg28_1, 8192, 512, stream=stream0)
        buf1247 = reinterpret_tensor(buf1240, (8192, 512), (512, 1), 0); del buf1240  # reuse
        # Topologically Sorted Source Nodes: [x_237], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf1246, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1247)
        buf1251 = reinterpret_tensor(buf1247, (16, 512, 512), (262144, 512, 1), 0); del buf1247  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_150], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf1251, arg31_1, arg32_1, 8192, 512, stream=stream0)
        buf1254 = reinterpret_tensor(buf1251, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf1251  # reuse
        # Topologically Sorted Source Nodes: [x_239], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf1254, 524288, 8, stream=stream0)
        buf1265 = buf1232; del buf1232  # reuse
        buf1278 = buf1219; del buf1219  # reuse
        # Topologically Sorted Source Nodes: [z_42, z_43], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_26.run(buf1254, buf1172, buf1265, buf1278, 4210688, stream=stream0)
        buf1255 = reinterpret_tensor(buf1246, (8192, 512), (512, 1), 0); del buf1246  # reuse
        # Topologically Sorted Source Nodes: [x_240], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf1254, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1255)
        buf1213 = reinterpret_tensor(buf1209, (16, 512, 512), (262144, 512, 1), 0); del buf1209  # reuse
        buf1214 = buf1213; del buf1213  # reuse
        buf1259 = reinterpret_tensor(buf1255, (16, 512, 512), (262144, 512, 1), 0); del buf1255  # reuse
        buf1260 = buf1259; del buf1259  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_144, input_189, layer_norm_151, input_198], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_25.run(buf1214, buf1260, arg47_1, arg48_1, 8192, 512, stream=stream0)
        buf1266 = buf1233; del buf1233  # reuse
        # Topologically Sorted Source Nodes: [x_242], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf1265, buf1266, 4227072, stream=stream0)
        del buf1265
        buf1268 = reinterpret_tensor(buf1254, (8192, 512), (512, 1), 0); del buf1254  # reuse
        # Topologically Sorted Source Nodes: [x_242], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg36_1, buf1266, buf1267, alpha=1, beta=1, out=buf1268)
        del arg36_1
        del buf1267
        buf1279 = buf1266; del buf1266  # reuse
        # Topologically Sorted Source Nodes: [x_246], Original ATen: [aten.addmm]
        stream0 = get_raw_stream(0)
        triton_poi_fused_addmm_20.run(buf1278, buf1279, 4227072, stream=stream0)
        buf1281 = reinterpret_tensor(buf1103, (8192, 512), (512, 1), 0); del buf1103  # reuse
        # Topologically Sorted Source Nodes: [x_246], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg22_1, buf1279, buf1280, alpha=1, beta=1, out=buf1281)
        del arg22_1
        del buf1279
        del buf1280
        buf1215 = reinterpret_tensor(buf1073, (8192, 512), (512, 1), 0); del buf1073  # reuse
        # Topologically Sorted Source Nodes: [x_230], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf1214, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1215)
        buf1261 = reinterpret_tensor(buf1214, (8192, 512), (512, 1), 0); del buf1214  # reuse
        # Topologically Sorted Source Nodes: [x_241], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf1260, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1261)
        buf1272 = reinterpret_tensor(buf1268, (16, 512, 512), (262144, 512, 1), 0); del buf1268  # reuse
        buf1273 = buf1272; del buf1272  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_153, input_201], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1273, arg37_1, arg38_1, 8192, 512, stream=stream0)
        del arg37_1
        del arg38_1
        buf1285 = reinterpret_tensor(buf1281, (16, 512, 512), (262144, 512, 1), 0); del buf1281  # reuse
        buf1286 = buf1285; del buf1285  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_155, input_204], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1286, arg23_1, arg24_1, 8192, 512, stream=stream0)
        del arg23_1
        del arg24_1
        buf1274 = reinterpret_tensor(buf1260, (8192, 512), (512, 1), 0); del buf1260  # reuse
        # Topologically Sorted Source Nodes: [x_243], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg40_1, reinterpret_tensor(buf1273, (8192, 512), (512, 1), 0), reinterpret_tensor(arg39_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1274)
        del arg39_1
        del arg40_1
        buf1336 = reinterpret_tensor(buf1182, (16, 512, 512), (262144, 512, 1), 0); del buf1182  # reuse
        buf1337 = buf1336; del buf1336  # reuse
        buf1345 = reinterpret_tensor(buf1228, (16, 512, 512), (262144, 512, 1), 0); del buf1228  # reuse
        buf1346 = buf1345; del buf1345  # reuse
        buf1354 = reinterpret_tensor(buf1274, (16, 512, 512), (262144, 512, 1), 0); del buf1274  # reuse
        buf1355 = buf1354; del buf1354  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_140, layer_norm_147, layer_norm_154, input_184, input_193, input_202], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_27.run(buf1337, buf1346, buf1355, arg41_1, arg42_1, 8192, 512, stream=stream0)
        del arg41_1
        del arg42_1
        buf1287 = reinterpret_tensor(buf1273, (8192, 512), (512, 1), 0); del buf1273  # reuse
        # Topologically Sorted Source Nodes: [x_247], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg26_1, reinterpret_tensor(buf1286, (8192, 512), (512, 1), 0), reinterpret_tensor(arg25_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1287)
        del arg25_1
        del arg26_1
        del buf1286
        buf1338 = buf1143; del buf1143  # reuse
        # Topologically Sorted Source Nodes: [input_185], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf1337, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf1338)
        buf1347 = buf1134; del buf1134  # reuse
        # Topologically Sorted Source Nodes: [input_194], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf1346, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf1347)
        buf1356 = buf1125; del buf1125  # reuse
        # Topologically Sorted Source Nodes: [input_203], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg44_1, reinterpret_tensor(buf1355, (8192, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 101), (1, 512), 0), alpha=1, beta=1, out=buf1356)
        del arg43_1
        del arg44_1
        buf1291 = reinterpret_tensor(buf1287, (16, 512, 512), (262144, 512, 1), 0); del buf1287  # reuse
        buf1292 = buf1291; del buf1291  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_156, input_205], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1292, arg27_1, arg28_1, 8192, 512, stream=stream0)
        del arg27_1
        del arg28_1
        buf1293 = reinterpret_tensor(buf1355, (8192, 512), (512, 1), 0); del buf1355  # reuse
        # Topologically Sorted Source Nodes: [x_248], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg30_1, reinterpret_tensor(buf1292, (8192, 512), (512, 1), 0), reinterpret_tensor(arg29_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1293)
        del arg29_1
        del arg30_1
        buf1297 = reinterpret_tensor(buf1293, (16, 512, 512), (262144, 512, 1), 0); del buf1293  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_157], Original ATen: [aten.native_layer_norm]
        stream0 = get_raw_stream(0)
        triton_per_fused_native_layer_norm_22.run(buf1297, arg31_1, arg32_1, 8192, 512, stream=stream0)
        del arg31_1
        del arg32_1
        buf1300 = reinterpret_tensor(buf1297, (16, 512, 64, 8), (262144, 512, 8, 1), 0); del buf1297  # reuse
        # Topologically Sorted Source Nodes: [x_250], Original ATen: [aten._softmax]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_23.run(buf1300, 524288, 8, stream=stream0)
        buf1301 = reinterpret_tensor(buf1292, (8192, 512), (512, 1), 0); del buf1292  # reuse
        # Topologically Sorted Source Nodes: [x_251], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg46_1, reinterpret_tensor(buf1300, (8192, 512), (512, 1), 0), reinterpret_tensor(arg45_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1301)
        del arg45_1
        del arg46_1
        buf1311 = reinterpret_tensor(buf1346, (8192, 512), (512, 1), 0); del buf1346  # reuse
        # Topologically Sorted Source Nodes: [x_253], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg10_1, reinterpret_tensor(buf1300, (8192, 512), (512, 1), 0), reinterpret_tensor(arg9_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1311)
        del arg10_1
        del arg9_1
        buf1305 = reinterpret_tensor(buf1301, (16, 512, 512), (262144, 512, 1), 0); del buf1301  # reuse
        buf1306 = buf1305; del buf1305  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_158, input_207], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1306, arg47_1, arg48_1, 8192, 512, stream=stream0)
        del arg47_1
        del arg48_1
        buf1315 = reinterpret_tensor(buf1311, (16, 512, 512), (262144, 512, 1), 0); del buf1311  # reuse
        buf1316 = buf1315; del buf1315  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_160, input_210], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1316, arg11_1, arg12_1, 8192, 512, stream=stream0)
        del arg11_1
        del arg12_1
        buf1307 = reinterpret_tensor(buf1337, (8192, 512), (512, 1), 0); del buf1337  # reuse
        # Topologically Sorted Source Nodes: [x_252], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg50_1, reinterpret_tensor(buf1306, (8192, 512), (512, 1), 0), reinterpret_tensor(arg49_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1307)
        del arg49_1
        del arg50_1
        buf1342 = reinterpret_tensor(buf1215, (16, 512, 512), (262144, 512, 1), 0); del buf1215  # reuse
        buf1343 = buf1342; del buf1342  # reuse
        buf1351 = reinterpret_tensor(buf1261, (16, 512, 512), (262144, 512, 1), 0); del buf1261  # reuse
        buf1352 = buf1351; del buf1351  # reuse
        buf1361 = reinterpret_tensor(buf1307, (16, 512, 512), (262144, 512, 1), 0); del buf1307  # reuse
        buf1362 = buf1361; del buf1361  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_145, layer_norm_152, layer_norm_159, input_190, input_199, input_208], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_27.run(buf1343, buf1352, buf1362, arg51_1, arg52_1, 8192, 512, stream=stream0)
        del arg51_1
        del arg52_1
        buf1317 = reinterpret_tensor(buf1306, (8192, 512), (512, 1), 0); del buf1306  # reuse
        # Topologically Sorted Source Nodes: [x_254], Original ATen: [aten.addmm]
        extern_kernels.addmm(arg14_1, reinterpret_tensor(buf1316, (8192, 512), (512, 1), 0), reinterpret_tensor(arg13_1, (512, 512), (1, 512), 0), alpha=1, beta=1, out=buf1317)
        del arg13_1
        del arg14_1
        del buf1316
        buf1344 = reinterpret_tensor(buf10, (8192, 1), (1, 1), 0); del buf10  # reuse
        # Topologically Sorted Source Nodes: [input_191], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf1343, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf1344)
        del buf1343
        buf1353 = reinterpret_tensor(buf1160, (8192, 1), (1, 1), 0); del buf1160  # reuse
        # Topologically Sorted Source Nodes: [input_200], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf1352, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf1353)
        del buf1352
        buf1363 = reinterpret_tensor(buf1159, (8192, 1), (1, 1), 0); del buf1159  # reuse
        # Topologically Sorted Source Nodes: [input_209], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf1362, (8192, 512), (512, 1), 0), reinterpret_tensor(arg53_1, (512, 1), (1, 512), 0), out=buf1363)
        del arg53_1
        del buf1362
        buf1321 = reinterpret_tensor(buf1317, (16, 512, 512), (262144, 512, 1), 0); del buf1317  # reuse
        buf1322 = buf1321; del buf1321  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_161, input_211], Original ATen: [aten.native_layer_norm, aten.mish]
        stream0 = get_raw_stream(0)
        triton_per_fused_mish_native_layer_norm_21.run(buf1322, arg15_1, arg16_1, 8192, 512, stream=stream0)
        del arg15_1
        del arg16_1
        buf1323 = buf1110; del buf1110  # reuse
        # Topologically Sorted Source Nodes: [input_212], Original ATen: [aten.addmm]
        extern_kernels.mm(reinterpret_tensor(buf1322, (8192, 512), (512, 1), 0), reinterpret_tensor(arg17_1, (512, 4), (1, 512), 0), out=buf1323)
        del arg17_1
        del buf1322
        buf1325 = buf1278; del buf1278  # reuse
        # Topologically Sorted Source Nodes: [z_44], Original ATen: [aten.cat]
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_28.run(buf1300, buf1323, arg18_1, buf1324, arg19_1, arg20_1, buf1325, 4210688, stream=stream0)
        del arg18_1
        del arg19_1
        del arg20_1
        del buf1300
        del buf1323
        buf1326 = reinterpret_tensor(buf1152, (5, 8192, 512), (4194304, 512, 1), 0); del buf1152  # reuse
        # Topologically Sorted Source Nodes: [x_255], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf1325, (5, 8192, 514), (0, 514, 1), 0), reinterpret_tensor(arg55_1, (5, 514, 512), (263168, 1, 514), 0), out=buf1326)
        del arg55_1
        del buf1325
        buf1330 = reinterpret_tensor(buf1326, (5, 16, 512, 512), (4194304, 262144, 512, 1), 0); del buf1326  # reuse
        buf1331 = buf1330; del buf1330  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_162, input_213], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mish_mul_native_layer_norm_29.run(buf1331, arg56_1, arg57_1, arg58_1, 40960, 512, stream=stream0)
        del arg56_1
        del arg57_1
        del arg58_1
        buf1332 = reinterpret_tensor(buf1118, (5, 8192, 512), (4194304, 512, 1), 0); del buf1118  # reuse
        # Topologically Sorted Source Nodes: [x_257], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf1331, (5, 8192, 512), (4194304, 512, 1), 0), reinterpret_tensor(arg59_1, (5, 512, 512), (262144, 1, 512), 0), out=buf1332)
        del arg59_1
        del buf1331
        buf1364 = reinterpret_tensor(buf1332, (5, 16, 512, 512), (4194304, 262144, 512, 1), 0); del buf1332  # reuse
        buf1365 = buf1364; del buf1364  # reuse
        # Topologically Sorted Source Nodes: [layer_norm_163, input_214], Original ATen: [aten.native_layer_norm, aten.mul, aten.add, aten.mish]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mish_mul_native_layer_norm_29.run(buf1365, arg60_1, arg61_1, arg62_1, 40960, 512, stream=stream0)
        del arg60_1
        del arg61_1
        del arg62_1
        buf1366 = buf1153; del buf1153  # reuse
        # Topologically Sorted Source Nodes: [input_215], Original ATen: [aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf1365, (5, 8192, 512), (4194304, 512, 1), 0), reinterpret_tensor(arg63_1, (5, 512, 101), (51712, 1, 512), 0), out=buf1366)
        del arg63_1
        del buf1365
        buf1369 = reinterpret_tensor(buf1324, (2, 16, 512, 1), (8192, 512, 1, 16384), 0); del buf1324  # reuse
        buf1371 = buf1369; del buf1369  # reuse
        # Topologically Sorted Source Nodes: [x_258, dreg_bins_23, mul_167, x_259], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum]
        stream0 = get_raw_stream(0)
        triton_red_fused__softmax_linspace_mul_sum_30.run(buf1371, buf1368, arg64_1, buf1366, 16384, 101, stream=stream0)
        del arg64_1
        del buf1366
        del buf1368
        buf1339 = reinterpret_tensor(buf1140, (16, 512, 1), (512, 1, 8192), 0); del buf1140  # reuse
        buf1341 = buf1339; del buf1339  # reuse
        buf1360 = reinterpret_tensor(buf1341, (16, 512, 1), (512, 1, 1), 0); del buf1341  # reuse
        buf1372 = reinterpret_tensor(buf1131, (16, 512, 1), (512, 1, 1), 0); del buf1131  # reuse
        buf1373 = empty_strided_cuda((16, 512), (512, 1), torch.float32)
        # Topologically Sorted Source Nodes: [x_222, dreg_bins_20, mul_149, x_223, sign_20, abs_21, exp_33, sub_82, mul_152, G_15, sigmoid_15, gt_15, add_87, termination_21, sub_85, mul_155, x_233, dreg_bins_21, mul_153, x_234, sign_21, abs_22, exp_34, sub_84, reward_16, mul_156, G_16, sigmoid_16, gt_16, float_17, add_89, termination_22, sub_87, mul_159, x_244, dreg_bins_22, mul_157, x_245, sign_22, abs_23, exp_35, sub_86, reward_17, mul_160, G_17, sigmoid_17, gt_17, float_18, add_91, termination_23, alive, mul_169, sign_23, abs_24, exp_37, sub_92, Q_5, sum_68, q, boot, value_92], Original ATen: [aten._softmax, aten.linspace, aten.mul, aten.sum, aten.sign, aten.abs, aten.exp, aten.sub, aten.add, aten.sigmoid, aten.gt, aten.clamp, aten.rsub, aten._to_copy, aten.div, aten.nan_to_num]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax__to_copy_abs_add_clamp_div_exp_gt_linspace_mul_nan_to_num_rsub_sigmoid_sign_sub_sum_35.run(buf1360, buf1338, buf1347, buf1356, buf1344, arg54_1, buf1353, buf1363, buf1371, buf1372, buf1373, 8192, 101, stream=stream0)
        del buf1338
        del buf1347
        del buf1356
        # Topologically Sorted Source Nodes: [topk_5], Original ATen: [aten.topk]
        buf1374 = torch.ops.aten.topk.default(buf1373, 64, 1)
        buf1376 = buf1374[1]
        assert_size_stride(buf1376, (16, 64), (64, 1))
        del buf1374
        buf1377 = reinterpret_tensor(buf1167, (16, 1), (1, 16), 0); del buf1167  # reuse
        buf1378 = buf1165; del buf1165  # reuse
        buf1386 = reinterpret_tensor(buf1164, (1, 16, 1), (16, 1, 16), 0); del buf1164  # reuse
        buf1383 = empty_strided_cuda((16, ), (1, ), torch.int64)
        buf1394 = empty_strided_cuda((16, 5), (5, 1), torch.float32)
        buf1389 = reinterpret_tensor(buf1394, (16, 1), (5, 1), 0)  # alias
        buf1392 = reinterpret_tensor(buf1394, (16, 1), (5, 1), 3)  # alias
        buf1393 = reinterpret_tensor(buf1394, (16, 1), (5, 1), 4)  # alias
        buf1390 = reinterpret_tensor(buf1394, (16, 1), (5, 1), 1)  # alias
        buf1391 = reinterpret_tensor(buf1394, (16, 1), (5, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [elite_value_5, amax_5, sub_94, mul_171, score_10, sum_69, score_11, logits, exponential_, log_10, gumbels, add_99, y_soft, index_6, sum_70, components], Original ATen: [aten.gather, aten.amax, aten.sub, aten.mul, aten.exp, aten.sum, aten.div, aten.log, aten.exponential, aten.neg, aten.add, aten._softmax, aten.argmax, aten.stack]
        stream0 = get_raw_stream(0)
        triton_per_fused__softmax_add_amax_argmax_div_exp_exponential_gather_log_mul_neg_stack_sub_sum_36.run(buf1376, buf1373, buf27, buf1360, buf1372, buf1344, arg54_1, buf1353, buf1363, buf1371, buf1377, buf1378, buf1386, buf1383, buf1389, buf1392, buf1393, buf1390, buf1391, 15, 16, 64, stream=stream0)
        del arg54_1
        del buf1344
        del buf1353
        del buf1360
        del buf1363
        del buf1371
        del buf1372
        del buf27
        buf1385 = buf1168; del buf1168  # reuse
        buf1388 = reinterpret_tensor(buf1166, (3, 16, 1, 2), (32, 2, 2, 1), 0); del buf1166  # reuse
        buf1387 = buf1385; del buf1385  # reuse
        # Topologically Sorted Source Nodes: [elite_actions_5, mul_172, sum_71, normalizer_5, mean_16, gather_14], Original ATen: [aten.gather, aten.mul, aten.sum, aten.add, aten.div]
        stream0 = get_raw_stream(0)
        triton_per_fused_add_div_gather_mul_sum_37.run(buf1387, buf1376, buf1373, buf1377, buf1378, buf1172, buf1383, buf1386, buf1388, 96, 64, stream=stream0)
        del buf1373
        del buf1377
        del buf1378
        del buf1386
        buf1384 = empty_strided_cuda((16, 2), (2, 1), torch.float32)
        # Topologically Sorted Source Nodes: [clamp_12], Original ATen: [aten.clamp]
        stream0 = get_raw_stream(0)
        triton_poi_fused_clamp_38.run(buf1383, buf1376, buf1172, buf1384, 32, stream=stream0)
        del buf1172
        del buf1376
        del buf1383
    return (buf1384, buf1387, reinterpret_tensor(buf1388, (16, 3, 2), (2, 32, 1), 0), buf1394, )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((16, 1121), (1121, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((256, 1121), (1121, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((512, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((4, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    arg20_1 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    arg21_1 = rand_strided((512, 514), (514, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((3, 16, 2), (32, 2, 1), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.bool)
    arg35_1 = rand_strided((512, 514), (514, 1), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((101, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((101, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((1, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((1, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((5, 512, 514), (263168, 514, 1), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((5, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((5, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((5, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((5, 512, 512), (262144, 512, 1), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((5, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((5, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((5, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((5, 101, 512), (51712, 512, 1), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((5, 101), (101, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
