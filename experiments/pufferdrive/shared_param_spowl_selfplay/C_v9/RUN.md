# C_v9 运行与结果

在本目录执行。当前机器沿用 tdmpc2/.venv 和同一项目下的原生构建资源、C_v6—C_v8 模块与训练池。下列命令只在恢复中断任务时使用，正在运行时无需重复启动。

```bash
tmux new-session -d -s cv9_400k -c "$PWD" ./launch.sh
tmux new-session -d -s cv9_studies -c "$PWD" ./studies.sh
tail -n 10 logs/pipeline.log logs/studies.log
```

- launch.sh 串行管理 A、B、C、D。每组优先从本组 checkpoints/resume.pt 恢复，首次分叉只读使用 ../C_v7/D/checkpoints/resume_200k.pt。预拟合与工程短测已有完成记录时不重复执行。
- 如需保存，在当前组训练阶段向对应 train.py 进程单独发 SIGUSR1。SIGTERM 请求在完整向量批次结束后保存并退出。不要对调度器或评估器群发信号。
- 五个里程碑的轻量模型保存在每组 checkpoints/step-xxxxxxxx.pt。225K 和 275K 位于向量批次内部，模型取精确更新，完整续训状态取随后批次边界。最后的 final.pt 与 300K 权重共用同一文件内容。
- studies.sh 等待各组产物，然后执行同状态评分、联合事件探针、原生首动作干预与配对统计。机制分析的缓存放在 artifacts/，完成标记为 logs/*.done。不会更新正式 Actor 或修改历史权重。
- 固定集结果在各组 evaluations/。两套复评在 independent/ 与 fresh/。R 的历史结果按来源读取。学习曲线见 learning_curve.csv，配对统计和逐层分析见 analysis/，主文为 REPORT_CV9.md。
