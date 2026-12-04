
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
