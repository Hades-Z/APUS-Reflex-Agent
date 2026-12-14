# 评测部署：链路先通，再跑题

一天真实部署的教训。症状常是"答错""缺分""Langfuse 无轨迹"，原因几乎都在链路上。

## 四条通道，四个 token

| 通道 | 发送方 | 接收方校验 |
|---|---|---|
| `/v1/events` | APUS | Hub `AUTOEVAL_CALLBACK_TOKEN` |
| `…/backend-result` | APUS | 流水线 `PIPELINE_API_TOKEN` |
| `/v1/evaluations/<id>/results` | 流水线 | Hub `AUTOEVAL_CALLBACK_TOKEN` |
| `/v1/runs` | 流水线 | APUS `DSH_SERVICE_TOKEN` |

部署前一次比对四对哈希，别逐个撞 401。`AUTOEVAL_CALLBACK_TOKEN` 两侧同名同值，但**不等于** `PIPELINE_API_TOKEN`。

## Langfuse 地址

`LANGFUSE_BASE_URL` 写 Docker 主机名（`langfuse-langfuse-web-1`）跨网络必超时。容器内请求返回 **401** 才叫通。写错不报错，只在写 Score 时留 `ConnectTimeout`。

## 轨迹与 Score 是两条路

要分别读回。Langfuse v4 只能查 ClickHouse（`events_full`、`scores`）。**轨迹已收口后事件缺失不可补发**，只能改对配置重跑。

## 重建容器会重置变量

`--env-file` 没写的全回默认。漏 `DSH_MAX_RUN_REQUEST_BYTES` → 上限 64 MiB 变 4 MiB → 8 个 job 全报 `HarnessAcceptanceUnconfirmed`（不是 413）。

重建后核四项：`/v1/capabilities` 上限、四对 token、`DSH_PATCHES`、实际 bundle 文件名。

三个预算须满足 `run ≤ min(reading, pending)`，各自 ≤ 1 GiB。

## 两臂参数必须同值

`pendingHandoffs`、预算、超时都一样，否则差异可能来自参数。`diff` 后只剩功能开关三行才算合格。

## 诊断写到能读到的地方

运行时 stderr 进 400 行环形缓冲，**不进容器日志**。写 Session 事件（`ignorable: true`）、状态文件、或 `DSH_DIAG_*_FILE`。诊断只读，不得改判定。

## 插桩前确认加载哪个文件

`lib/types/index.js`（tsc）与 `lib/types-<hash>.js`（tsdown）是两份，`mount.js` 用后者。改错＝补丁从不触发。插桩后要制造一次失败确认真出现。

## 产物换名用旧名挂载

tsdown 按哈希改名，新名在只读根建不了挂载点。按旧名覆盖，`mount.js` 不用改。

本机 Node 20 缺 zstd，构建设试都在远端 Node 24 容器跑。

## 轮询要能主动结束

`… && break` 查旧变量会睡到超时。拿到结果就杀后台任务。

---

## 我自己踩的坑

- **先猜后验**：先怀疑超时、并发、内存，全错。真正线索是打印运行时内部状态。
- **改错文件两次**：插桩打在 `types/index.js`，实际加载 `types-B9oiX5vj.js`，白跑两轮 4000 轮重放。
- **重建容器丢预算**：同一个错误犯两次，都是没按清单核对。
- **用错计数器**：`status().pending` 是待投递事件数，不是写入槽位，误判三轮。
- **两臂参数不同值**：一度只改 off 臂 patch，差异不可归因。
