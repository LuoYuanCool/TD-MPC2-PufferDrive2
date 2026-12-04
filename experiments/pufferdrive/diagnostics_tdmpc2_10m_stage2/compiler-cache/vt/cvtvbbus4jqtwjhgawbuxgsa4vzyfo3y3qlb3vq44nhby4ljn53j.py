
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
