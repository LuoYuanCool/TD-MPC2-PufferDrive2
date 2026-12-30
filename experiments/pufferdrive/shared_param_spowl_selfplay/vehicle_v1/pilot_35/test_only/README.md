# Pilot35 方案与证据

先读 [Pilot35 设计](Pilot35.md)。[交互对照](comparison.html) 是一个离线页面，可选 17 种介入安排，逐图查看新增、丢失和每辆车的首次终局。只用训练池的冻结策略，结果不属于 Pilot35。

## 复算步骤

在本目录运行，使用 Python 3.10 或更新版、NumPy 和 pandas。前三个脚本从 JSON 和既有混合成败表重新汇总相应 CSV，第四个检查关键结果，最后一个再生成离线页面。已有计算结果见 [检查输出](checks.txt)。

```powershell
python -B code/analyze_feedback.py
python -B code/analyze_handoff.py
python -B code/analyze_prefix.py
python -B code/check35.py
python -B code/view35.py
```

使用 PyTorch 的测试可在 data 目录下运行 `python -B ../code/test35.py`。实测 PyTorch 2.7.1，CPU，FP32。最后一项以历史动作作为数值输入并加合成 logit 偏移，不能解释为对真实训练步的实测干预。[算子结果](test35.txt)

## 原始数据如何复查

- [五版同时段](data/comparison.csv) 中 mean、sd 均按百分点计，always 为 11 次都到达的车数。34 的原始停止点单列在 [48722.json](data/48722.json)。[旧记录龄](data/samples.csv) 的 b 和 end 是包边界。
- [场景筛选](sources/teacher_filter.py) 及 [原始逐车混合表](data/train_mixes.csv) 可还原 [111 图名单](data/cases35.json)。oldest=250 表示候选来自 340k、300k、250k，使用的是同一次 Pilot31-D 的历史检查点。base、nom 表示当前策略和原先入选的组合结果，team 是使用教师的车辆，new 是额外救回的车辆。两者可能不同。
- [实时反馈](code/feedback35.py) 和 [短时交还](code/handoff35.py) 的原始文件为 data/feedback_0.json、feedback_1.json、handoff_0.json、handoff_1.json。0 为纵向，1 为转向。每次存全部车辆的首次结果、焦点车时长和前十帧控制。按同图两种符号配对汇总，valid 表示对照复现、扰动有效且能够到达交还点。分组 all 含未筛选的 222 次。多种规则共享起点，不能当成独立样本相加。
- [组内交还](code/prefix35.py) 的 [逐车结果](data/prefix35.json) 及 [逐窗口汇总](data/prefix.csv) 中 lo、hi 采用从零开始左闭右开区间，[90,90) 为当前策略全自主，[0,90) 维持原方案授权。teacher_frames 按仍在交互的全部教师车计，包括已记分仍响应的车。target 是额外 202 辆中的成功数。target_safe 再要求本图原成功车无损且无新增事故。all_target_clean 还要求该图所选目标全过。
- 统一用 0 表示成功，1 碰撞，2 驶出，3 超时。clean 的定义仅用于辅助组的净收益检验。原生开发集仍按 [首次终局规则](sources/eval11_orig.py#L64) 计分。

## 冻结仿真如何运行

这部分需要原始的 pilot_31 和 pilot_11 项目、D 组快照、评测指纹、地图及原环境，不适合当作独立训练器执行。复核时从原 pilot_31 目录调用原环境的 Python，ARM=D、CUDA_VISIBLE_DEVICES 为空，DST 为独立诊断目录，放入 cases35.json 及三个仿真脚本，将该目录追加到模块搜索路径。每个扰动脚本分别调用 run(0)、run(1)，无扰动脚本调用 run()。产物只写 DST。请勿用打包的 sources 目录替换现有工程。包内为可索引源码快照，保留历史路径和导入，未附带任何模型权重，也不包含地图或完整项目依赖。

## 主要源码对应位置

|历史任务|源码及核心记录|
|---|---|
|29|[显式运动路径](sources/net29.py#L46) · [点目标与响应](sources/operators29.py#L34) · [监督组](sources/loss29.py#L307) · [覆盖记录](data/coverage.csv)|
|31-D|[稳定熵与 F 监督](sources/p31_fast.py#L6) · [H3](sources/learner31.py#L9) · [积分](sources/imagination.py#L28) · [主时钟](sources/train31.py#L243) · [正式点](data/31_scores.csv)|
|32|[参数修正](sources/ops32.py#L104) · [调用顺序](sources/loss32.py#L244) · [换轴](data/32_axis.csv)|
|33|[开训时版本](sources/loss33_at_start.py.txt#L145) · [逐项强度](data/33_terms.csv) · [冻结互换](data/test_switch.csv) · [方向检验](data/h3_ci.csv)|
|34|[双路径输出](sources/net34.py#L106) · [联合求解](sources/pilot34_core.py#L85) · [更新](sources/loss34.py#L179) · [采样](sources/bank34.py#L88) · [实测分解](data/decomp.csv)|
|35|[参考算子](code/ops35.py) · [测试](code/test35.py) · [论文索引](data/papers.csv)|

目录下的 SHA256SUMS.txt 列出本包各文件的校验值，不含自身与压缩包。
