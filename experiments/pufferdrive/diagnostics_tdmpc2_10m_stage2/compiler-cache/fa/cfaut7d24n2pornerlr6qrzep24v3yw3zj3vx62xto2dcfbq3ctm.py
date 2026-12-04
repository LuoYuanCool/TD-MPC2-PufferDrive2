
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
