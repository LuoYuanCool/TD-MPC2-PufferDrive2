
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
