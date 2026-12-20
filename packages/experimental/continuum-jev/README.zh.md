---
description: "为 APUS 产品配置方案提供可编辑的 Session 记忆默认值和受保护的 Reflex/Jev 写入与相关性判断。"
kind: package-bundle
---

# @deepseek-ai/dsh-experimental-continuum-jev

[English](README.md) | 中文

## 概述

APUS Reflex Agent Full 和 Lite 默认启用会话记忆。`workspace` 中已提交的用户消息可按原文记录，执行事实由 Reflex 核验。每轮召回数量受限，`history_read` 可读回压缩前的原文。远程判断仅允许受控策略下的 `system-one` 提供方和 `workspace` 数据，仍须核对凭据、提供方就绪状态、准备记录持久化、网络和响应。关闭记忆或 Reflex、选择 `local-only` 仍然有效。Reflex 不可用时，主动召回不注入任何记录，写入规则不变。

## 目录

- [使用本包](#use-this-package)
- [理解实现](#understand-the-implementation)
- [Model Experience](#model-experience)
- [已知限制与后续工作](#known-limitations-and-deferred-work)
- [开发备注](#dev-note)

<a id="use-this-package"></a>
## 使用本包

### 选择配置方案层

APUS Desktop 和 Web 启动器为新建和已有普通配置方案选择已安装的此 bundle。其他配置方案通过[配置方案组合参考](../../boot/app-boot/README.zh.md)在 `dsh.profile.bundles` 中选择本包名称。[bundle 补丁](cordis.patch.yml) 在用户配置方案补丁下方挂载 `continuum-memory` 和 `continuum-jev` Reflex 服务。记忆运行需要单独挂载的 Reflex 提供方，并且 `continuum-jev` 处于 `shadow` 或 `active` 模式；Safe Mode 保留独立恢复配置方案。

Full 和 Lite 产品 bundle 默认开启记忆。要关闭记忆，请保存以下配置方案补丁：

```yaml
- id: continuum-memory
  config:
    enabled: false
```

产品提供方默认记忆模式为 `active`、准入为 `user-message`、执行准入为 `verified`、候选池为 `lexical`、相关性选择为 `rank`、作用域为 `workspace`，记忆开关默认 true。bundle 保持 `maxCandidates: 8`、`maxPool: 200`、`maxExcerptBytes: 2048` 和 `maxTotalBytes: 8192`。部分已保存配置保留这些默认值，明确设置的 `enabled: false`、`mode: off`、`admission: explicit` 或 `compaction`，以及空作用域仍生效。无效开关修改不会改变已接受的设置。关闭记忆或 Reflex 后停止新准入和召回，持久记录及会话历史中已记录的召回保留。重新打开同一 Session 会恢复其记录。此层不会自动合并无关 Session，也不授予任务记忆访问权。

### 配置 Reflex 判断

bundle 将 Reflex 服务设为 `mode: active`，并使用受控出站策略，仅允许 Provider ID `system-one` 和数据分类 `workspace`。服务单独使用时仍默认 `off` 且采用 `privacyPolicy: { mode: local-only }`；其他组合必须自行选择策略。配置 `mode`、`selection`（active 可用 `rank` 或 `threshold`，其他模式默认 `rank`）、`minRelevance`（默认 0.7，供 `threshold` 或互补选证使用）、`routeAbove`（默认 16）、`minRouteProbability`（默认 0.5）、`tagsPath`（可选，指定版本化分类文件，不能与内联 `tags` 并用）、`minTagProbability`（默认 0.5）、`maxQuotedChars`（默认 600，打标问题引用长原话的开头和结尾）、`maxQueryChars`（默认 500）、`timeoutMs`（默认 2000）、`maxRequestBytes`（默认 32768，bundle 设为 65536）、`privacyPolicy` 及 `sessionDataClasses`（默认 null，拒绝出站）。active 只采用带有自身已结算 Jev 分数的候选：`rank` 按相关性顺序保留每条已评分候选，`threshold` 只保留达到 `minRelevance` 的已评分候选；未取得有效判断时不补入记忆。写入时对每条被压缩原话逐个标签提问，概率达到 `minTagProbability` 的标签都会被打上，只有至少有一个标签的原话才进入索引。服务默认读取[图书馆分类的 23 个顶层类别](config/l1-memory-tags.json)。对照旧八类时，将 `tagsPath` 指向随包提供的[旧分类文件](config/l1-memory-tags-legacy.json)。`shadow` 记录两种判断，但索引全部被压缩原话，并按共同词召回。准入使用所解析 Jev provider 声明的执行域：声明为 `local` 的 provider（例如本机 Reflex 引擎）在所有策略下都会被准入，因为状态不离开本机；未声明执行域的 provider 保守归为 network。bundle 只批准现有 `system-one` Provider 和 `workspace` 数据；每次请求仍受凭据、Provider 就绪、持久化准备、网络和响应检查约束。配置 endpoint 或打开记忆开关不会扩大批准范围。移除旧 `minConfidence` 和 `maxSelections`：启动时明确拒绝单选配置，不会静默缩小召回。已有完整组合的部署仍可直接挂载默认 `ContinuumJevPlugin` 服务。

证据比较和相关性评分分别授权。网络提供方必须列入 `comparisonRemoteIds`（默认为空），并通过原有路由与数据分类检查。每道选择题发送前都要核对字节预算并确认私有准备回执。关闭时不发送比较请求。

`compareContinuumEvidence` 每步发送一道 `choice` 选择题。可比性（`scope`）和关系（`relation`）只使用两段原话、角色及可用的陈述时间，不接收当前问题。证据选用（`use`）接收已核实的关系和问题。回包须匹配模型和题号，并包含有效选项及完整分布。普通准入和相关性判定继续使用 `noul`。校准与复用规则见 [Continuum](../../context/continuum/README.zh.md)。

准备历史分类时，保留当前 `tagsPath`，将 `prepareTagsPath` 指向新版。受信任的调用方可对已授权 Session 调用 `ctx.continuumMemory.prepareTaxonomy(agent, maxRecords, signal)`。接口只判断能核对原事件的用户原话，不改变查询正在使用的分类。检查缺来源、失败和待处理记录；切换 `tagsPath` 之前先持久保存所属 Session。保留旧文件可回退。两份分类的版本相同而内容不同时，插件拒绝加载。

可选的[任务证据分类](config/l1-memory-tags-task-evidence.json)沿用同一组 23 类，但也对用户原话中的可复用要求、决定、项目事实和客观事实打标。查询路由和默认分类不变。使用 `user-and-task` 分类时，执行输出问题只接纳已陈述的要求或约束、复现行为、有依据的根因、具体产物修改和测试／构建结果；没有结论的原始输出、猜测、拟议下一步和无匹配搜索不进入记忆。执行记录另受 Core 的 2048 字符上限约束。

可选的[两层分类](config/l1-memory-tags-interface-children.json)在计算机类下增加通用的界面与流程子类。子类命中后，写入时同时记录其配置父类；父类判低不会跳过子类。界面字段子类可以用有界的控件行摘录代替首尾摘录。返回的 ID 只来自分类配置，不来自输入原文。

启用 `protectLexicalRecall` 后，即便独立 L1 路由没有选中匹配类别，已授权且词法分为正的候选仍可参与评分。同时启用 `evidenceSelection: true` 时，没有 L1 扩展的词法候选池也适用这条规则。分类成功但没有选中类别时，仅将直接命中项送评。混合检索还要在 Continuum 记忆服务中开启词法保护，因为它会在候选到达选择器之前过滤检索结果。

本地证据检查在说话人可核实时区分用户陈述和助手建议，并核对姓名、居住时长是否对应所问对象或地点。启用主动检查时，无限记忆先排除错配的摘录，再分配字节预算，最后根据保留下来的原话重新判断。计数范围有歧义时，选择器提示说明假设并分别给出数量。对部分明确的问法，还能标注同币种分项实付合计或有日期依据的日历天数差。这些规则不额外调用模型，不能核验所有最终回答。

启用 `evidenceSelection` 后，一笔已发生的支出、一次事件、一个日期或时长、某一版事实、比较中一方的属性，都可以为整道问题提供部分证据。提问或计划中也可能包含独立事实。同段提到目标值不影响已报告的测量结果，但询问目标值时不能套用这条规则。发言日期不一定是事件发生日期。用户寻求新建议时，过去的偏好、经历、已有资源和计划可用于新场景。仅凭旧助手建议不能认定用户偏好，计划也不能证明行动已完成。

评分前保留第一条匹配，顺延可识别的重复表述。不同数值、日期和更正仍保留独立来源。启用主动补证后，选择器会提示核对重复描述的购买和退款等调整。价格相同不能证明是同一笔交易，开放式查询查到的几笔支出也不能证明已经集齐全部费用。

设置 `evidenceSelection: true` 可在原有预算内优先选择互补摘录，默认关闭。开启后，两种选择模式均使用 `minRelevance` 下限，最多保留 `maxCandidates` 条。待评分条目超出批次容量时，重复摘录排在不同摘录之后。达标条目仍然过多时，先保留相关性最高的摘录，再优先选取能覆盖问题中尚未涉及的词、与已选内容重合较少的相关摘录。文本重合不能证明是同一事件，选择器不会合并原始记录。相关性下限需要针对实际提供方校准。该选项不新增判断阶段或权限。

启用互补选证后，分类失败时即使候选很少也会停止选择。`evaluation.emptyReason` 区分没有候选、分类结果为空、没有合格候选以及分数未达下限。判断失败时，决策的 `evaluation` 或写入准入回执记录 `failureStage`；提供方返回状态码时还会记录 `httpStatus`。插件不复制上游错误消息。

<a id="understand-the-implementation"></a>
## 理解实现

<details>
<summary>实现内部细节 — 点击展开</summary>

[产品记忆提供方](src/product-memory.ts) 继承 [Core 记忆实现](../../context/continuum/README.zh.md)，仅调整四个 schema 默认值，不改动 Core 默认值。Loader 组合和 ConfigForms 使用同一份经过校验的提供方配置。[Reflex 服务](src/index.ts) 在一次有界 Jev 请求中对前十六个召回候选评分；每个问题引用输入的前 `maxQueryChars` 个字符和候选摘录。独立 noul 答案估计相关性，不表示事实真伪或已校准准确率。未启用互补选证时，`rank` 稳定排序已评分候选，`threshold` 只保留达到 `minRelevance` 的候选。候选数超过 `routeAbove` 时，先判断回答当前问题需要哪些类别。选择器排除可比较的标签不匹配项，但保留受词法保护的命中。必需的分类失败，或所选类别和受保护的命中均为空时，active 不补入记忆。问题包含类别名称和描述；判断回执记录请求和选中的标签。在设置中关闭 Reflex 期间，选择和写入都记录 `provider-unavailable`，失败原因为 `reflex-disabled`：`rank` 保持基线顺序，`threshold` 不召回任何内容，写入不建立任何索引，行为与没有 Continuum 时一致；active 召回会记录提供方解析失败，并返回空选。

只有在 `shadow` 或 `active` 模式且挂载了 Jev 提供方时，服务才提供 `continuumMemoryAdmitter`，并在同一作用域挂载 [`dsh-tool-history-recall`](../../session-query/tool-history-recall/README.zh.md)，因此 admitter 和历史工具同时出现、同时消失。admitter 为 L1 索引挑选并标记被压缩的用户原话：每条原话按每个标签各提一个逐字引用该原话的 Noul 问题，，每个请求最多 16 问。默认分类给每条原话发送 16 问和 7 问两批请求，全部得到有效回答后才发布标签。每批候选记录为 `continuum/memory-admission`，包含被索引的 ID 及其标签、从零开始的批序号、本批候选数和整次准入的候选总数。off、shadow 模式及任何失败都把整批原话以无标签方式索引；Core 不会因为 Reflex 失败而丢弃被压缩的原话。

两种判断都由 profile 先追加 prepared receipt，flush 所属 Session，再通过持久化后端确认读回的数据完全一致，之后才发送请求。settled receipt 关联 prepared 事件序号，保留完整请求和校验后响应。版本化分类还记录配置摘要及先前成功的批次；未完成的分类不发布标签。每条 evaluation 还记录生效的选择策略；调用方提供时，同时记录提供候选时使用的检索上限和准入模式。取消保留 prepared 状态，不伪造成功；缺少持久化能力或屏障 I/O 失败时禁止发送，active 不补入记忆。只有 prepared 在发送前保证持久化；settled 随 Session 常规 flush 保存。历史 version-one receipt 继续可读，回放不会调用 Jev。拥有 Session 的 `selectContinuumMemory` 使用方必须提供持久化 beforeDispatch checkpoint；仅无 Session 消费者可省略该参数并自行记录输入。checkpoint 挂起期间失效的生命周期或卸载的 selector 不能继续发送请求。已发送后卸载不会撤回请求；迟到的排序不再采用，主模型不会采用本次 active 选择。

恢复执行准入时，插件按写入标识、候选顺序和分类版本核对已存批次。已结算批次直接复用原标签，不重复发送请求；只有准备记录的批次，也要核对同一请求和持久检查点后才能发出。

</details>

<a id="model-experience"></a>
## Model Experience

### 有界记忆相关性

#### 模型看到的内容

主模型接收 Core 提供的、保留来源引用的有界召回；使用 `threshold` 选择时，只包含 Reflex 判断与当前输入相关的记录，每条记录都给出供 `history_read` 使用的来源事件。受控策略允许配置的 `system-one` Provider 处理 `workspace` 分类时，Jev 会收到独立的 `noul` 问题：相关性问题引用输入的前几个字符和一段有界摘录，准入问题引用一条完整的被压缩用户原话。服务不读取工作区文件。

#### Token effect

每次选择最多发送一批相关性问题。使用默认分类时，路由和每条消息的写入判断各可增加两批问题。传输协议可能将每道题分别发送为一次 HTTP 请求。每批问题均受完整 JSON 字节数限制。启用互补选证或 `threshold` 后，如果没有更多达标的候选，剩余名额留空。

#### KV Cache effect

设置不变时，不同的选择结果只影响追加的召回内容。在[无限记忆](../../context/continuum/README.zh.md)中启用主动检查，还可能为系统提示增加一段固定的历史补查指引。

## 已知限制与后续工作

<a id="known-limitations-and-deferred-work"></a>

- 在设置中关闭 Reflex 期间，写入仍会记录 `provider-unavailable` 回执；不会产生索引项或召回，也不提供 `history_read` 和 `history_search`，重新开启 Reflex 后下一次请求恢复这两个工具。
- 服务不负责检索或记录。Core 负责 bundle 中基于 Session 的记录和生命周期；Reflex 判断不表示事实成立。
- 真实 Jev 质量和延迟必须在 gateway 可达且配置完整时测试；fake provider 不能证明模型效果。真实 headless 验收覆盖一个约束召回场景，`minRelevance` 和 `minTagProbability` 尚未用标注集校准。相关性请求位于每轮的关键路径上。
- 每批最多评分十六条。排名回执保留未评分的记录编号，但主动召回不会注入这些记录。语义索引、查询扩展和逐条数据分类属于后续工作。声明的 Session 数据分类覆盖候选及问题；本包没有检测其中密钥的数据分类器。

不发布运行时不变式伴生模块：请求与回执适配器不维护独立的持久投影。

<a id="dev-note"></a>
### 开发备注

本包保持实验性。Full 和 Lite 产品 bundle 默认开启有界的 Continuum 准入与召回；配置方案可关闭记忆或改用更严格的策略。服务器部署保留自身的显式组合和隐私策略。
