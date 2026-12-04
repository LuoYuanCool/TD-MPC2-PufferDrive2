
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
