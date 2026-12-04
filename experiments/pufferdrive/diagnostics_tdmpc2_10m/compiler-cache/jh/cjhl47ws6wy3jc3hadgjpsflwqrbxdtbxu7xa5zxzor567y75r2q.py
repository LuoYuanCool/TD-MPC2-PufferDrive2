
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
