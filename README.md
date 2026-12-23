# 产品设计

## 模块 A：LLM 驱动的数据血缘溯源

### 自动扫描数据，识别质量问题。

- 空值、重复值、异常值
- 字段类型、格式异常
- 主键唯一性、外键关联
- 数据分布和统计指标
- 根据调用规则进行溯源

## 模块 B：Agent 智能诊断

### 把数据质量问题转换成业务问题。

- 解释异常发生的原因
- 识别异常影响范围
- 判断问题严重等级
- 给出修复方案

## 模块 C：自动修复

### 通过工具调用实现可控的数据修复。

- 生成 SQL 修复语句
- 生成 Python 修复脚本
- 用户确认后执行修复
- 输出修复前后对比


| 优先级 | 内容           | 产品定位     | 实现策略                                    |
| ------ | -------------- | ------------ | ------------------------------------------- |
| P0     | BI 业务系统    | 核心业务入口 | 必须实现                                    |
| P0     | LLM 做数据溯源 | 核心智能能力 | 必须实现                                    |
| P0     | 兼容异构数据   | 数据接入能力 | MVP 支持至少两种格式                        |
| P1     | Agent 分工分层 | 架构扩展能力 | 先实现逻辑分层，视工期决定是否多 Agent      |
| P1     | SGLang 微调    | 模型优化能力 | 优先验证推理和 Tool Calling，微调作为可选项 |

# 技术架构

```mermaid
flowchart TB
    USER["用户 / 企业 BI 系统"]

    subgraph UI["BI 展示层"]
        DASH["业务指标看板"]
        REPORT["数据质量报告"]
        LINEAGE_UI["数据血缘可视化"]
        CHAT["Agent 交互诊断"]
    end

    subgraph INGEST["数据接入层"]
        CSV["CSV / Excel"]
        DB["MySQL / PostgreSQL / SQLite"]
        JSON["JSON / API"]
        CONNECTOR["统一数据接入适配器"]
    end

    subgraph DATA["数据处理层"]
        NORMALIZE["数据标准化"]
        PROFILE["数据 Profiling"]
        RULE["数据质量规则引擎"]
        METRIC["业务指标计算"]
    end

    subgraph LINEAGE["数据血缘层"]
        GRAPH["数据血缘关系图"]
        TABLE_LINEAGE["表级血缘"]
        COLUMN_LINEAGE["字段级血缘"]
        TRANSFORM["ETL / SQL 转换记录"]
        IMPACT["上下游影响分析"]
    end

    subgraph AGENT["Agent 智能层"]
        PLANNER["Planner Agent"]
        PROFILING["Data Profiling Agent"]
        TRACE["Lineage Agent"]
        DIAGNOSIS["Diagnosis Agent"]
        REPAIR["Repair Agent"]
        TOOLS["统一 Tool Registry"]
    end

    subgraph MODEL["模型推理层"]
        SGLANG["SGLang Runtime"]
        LLM["开源 LLM"]
        PROMPT["Prompt / Context Builder"]
    end

    USER --> UI
    CSV --> CONNECTOR
    DB --> CONNECTOR
    JSON --> CONNECTOR

    CONNECTOR --> NORMALIZE
    NORMALIZE --> PROFILE
    PROFILE --> RULE
    RULE --> METRIC

    CONNECTOR --> TRANSFORM
    TRANSFORM --> TABLE_LINEAGE
    TRANSFORM --> COLUMN_LINEAGE
    TABLE_LINEAGE --> GRAPH
    COLUMN_LINEAGE --> GRAPH
    GRAPH --> IMPACT

    UI --> PLANNER
    PLANNER --> PROFILING
    PLANNER --> TRACE
    PLANNER --> DIAGNOSIS
    PROFILING --> TOOLS
    TRACE --> TOOLS
    DIAGNOSIS --> TOOLS
    TOOLS --> RULE
    TOOLS --> GRAPH
    TOOLS --> IMPACT
    DIAGNOSIS --> REPAIR

    PLANNER <--> PROMPT
    PROFILING <--> PROMPT
    TRACE <--> PROMPT
    DIAGNOSIS <--> PROMPT
    REPAIR <--> PROMPT
    PROMPT <--> SGLANG
    SGLANG --> LLM

    METRIC --> UI
    RULE --> UI
    GRAPH --> LINEAGE_UI
    REPAIR --> REPORT
    DIAGNOSIS --> REPORT
```

# 技术分工


| 成员   | 职责             | 具体任务                               |
| ------ | ---------------- | -------------------------------------- |
| 四代目 | 数据质量产品专家 | 定义企业数据问题、BI 指标、检查规则    |
| Ys     | 数据分析与算法   | 异常检测、数据统计、规则计算           |
| 阳仔   | Agent 后端       | SGLang 接入、Agent 流程、工具调用      |
| 奥兰度 | 全栈             | 上传、数据质量报告、修复交互、工具调用 |
