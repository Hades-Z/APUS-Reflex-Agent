# TerminalBench 自由执行轨迹实施检查点

## 已实现的独立链路

- `TerminalBench/trace_catalog.py` 从多个 TB 版本索引官方任务，以规范化完整题面选择唯一 `(版本, case)`；重复题面要求调用方选择，修改题面不得受理。
- `TerminalBench/trace_service.py` 复用 `/execution-jobs` 底座，只启动任务环境。它不写 evaluation 身份、不调用 verifier、不投递评分；同一请求返回原作业。
- `TerminalBench/trace_remote_agent.py` 向 APUS 发送 `terminalbench-trace`、`trigger_kind=manual` 的普通运行，Session 使用 `trace-*`，不携带 evaluation/case 或事件地址。
- `deepseek_harness/attached_terminalbench_trace.py` 按多版本题面清单、执行地址、回调和 Session 校验准入。`service.py` 对自由执行不继承默认事件地址，并使用独立结果回调凭据。
- `packages/session/session-telemetry-autoeval` 可按 benchmark 排除外部遥测；自由执行的原生 Session 仍由 APUS 持久化。
- `deploy/terminalbench-trace-web.mjs` 提供独立 `/api/terminalbench/trace`，聊天框可提交完整题面、选择重复版本、查询状态、取消并打开对应原生 Session。普通聊天路径未改。

## 已取得的验证证据

- Benchamark 全部相关回归：272 passed、3 skipped（约 90 秒）。
- Harness `test_attached_terminalbench.py`、`test_attached_terminalbench_trace.py`、`test_service.py`：全部通过。
- Web 路由：4 项测试通过；Web 桥语法检查通过。
- 前端支线：5 个定向文件 141 项通过，隔离副本 TypeScript `tsc --noEmit` 通过。
- 遥测支线：7 个测试文件 37 项通过。
- 跨仓公开任务检查：TB40 `ks-solver-cpp` 的 `TraceRemoteAgent` 任务被 Harness 自由执行策略接受，身份为 `manual`、`trace-*`。

所有新增和修改文件仅保存在本地工作树；没有提交、部署、运行真实模型或发起真实评测。

## 尚未完成

1. 远端构建前端制品，在 `trajectorylog001` 为两臂各部署独立自由执行实例，并核验任务镜像。
2. 等双臂在途作业结束后更新 Web 桥与聊天框，保留各臂部署专用配置。
3. 从原公网聊天框分别执行一次真实 case，检查工具调用、原生 Session、冷读恢复、取消清理，以及原 evaluation、Score 和官方作业目录没有新增。
4. 完成部署例外与真实运行结果文档。方案与本地测试不能替代上述真实环境验收。
