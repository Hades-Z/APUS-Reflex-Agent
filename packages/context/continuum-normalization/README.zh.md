---
kind: package-reference
description: "使用受管理的本地 Python 进程为 Continuum 的独立 L1 候选排序。"
---

# Continuum 文本标准化

[English](README.md) | 中文

## 概述

挂载此提供方后，Continuum 增加一路独立的 L1 分类召回，不改变原有词法检索。提供方在本机运行 [Python 排序进程](../../../python/continuum-normalization/README.zh.md)。进程只接收本次读取有权使用的有效记忆，不调用模型。

## 目录

- [配置](#configuration)
- [模型体验](#model-experience)
- [已知限制与后续工作](#known-limitations-and-deferred-work)
- [开发备注](#dev-note)

<a id="configuration"></a>
## 配置

在运行本地 `subprocess` 提供方、Continuum 以及支持分类版本的 Jev 选择器的配置方案中，挂载 `@deepseek-ai/dsh-continuum-normalization`。`python` 指向已安装 `dsh-continuum-normalization` 的部署解释器。一个配置方案复用一个排序进程。允许排队时，请求按到达顺序等待。取消等待中的请求不会打断正在执行的请求。取消执行中的请求或协议失败时停止进程，后续请求可重新启动。提供方不记录语料正文。

| 配置项 | 默认值 | 用途 |
| --- | --- | --- |
| `python` | `python3` | 加载已安装排序包的解释器。 |
| `maxFrameBytes` | `4194304` | 单个完整协议帧的字节上限。 |
| `maxGrams` | `250000` | 一次查询和语料合计的窗口数量上限。 |
| `timeoutMs` | `3000` | 排队、启动进程和执行请求的总时限，单位为毫秒。 |
| `maxPendingRequests` | `1` | 索引和检索共用的请求总数上限，包含正在执行和排队的请求。若 16 个并发会话各发一个请求，设为 `16`；`1` 表示忙时不排队。 |
| `untaggedLimit` | `2` | 没有可比较标签的补偿候选上限；`0` 关闭补偿。 |

<a id="model-experience"></a>
## 模型体验

### L1 候选排序

#### What the model sees

主模型只接收最终的、有来源引用的记忆。Jev 接收类别判断问题及有界相关性摘录；Python 进程不生成模型指令。

#### Token effect

启用此路后，即使候选数没达到大池门禁阈值，也会判断查询类别。大候选池是否过滤取决于去重后的条数，`rank` 模式也遵守这一规则。摘录从有贡献的窗口附近截取原文，继续受原有字节和上下文预算约束。

#### KV Cache effect

挂载提供方不会向系统提示词增加内容；每次查询的召回文本可随选中的记录变化。

## 已知限制与后续工作

<a id="known-limitations-and-deferred-work"></a>

- 排序进程逐个处理请求。队列已满、请求超时或语料超出配置上限时，受影响的召回路径不可用。索引写入失败时，不会生成写入成功的回执。提供方不会截断语料或换用另一套分词器。候选归属由调用方负责，协议状态由进程负责，因此本包不另设运行时不变量插件。

<a id="dev-note"></a>
### 开发备注

无。
