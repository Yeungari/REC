# REC — 量规引导的证据一致性框架（跨题目自动作文评分与修订响应）

> **语言：** **简体中文** · [English](README.md)

**REC（Rubric-Guided Evidence Consistency）** 面向跨题目分析性自动作文评分，将量规引导的四分支多粒度证据选择与 D/S/U 选择性修订一致性约束整合于同一框架，联合评测跨题目静态评分、独立证据排序与受控修订响应。

<p align="center">
<img src="docs/images/framework.png" alt="REC 四分支框架总览">
<br>
<em><b>图 1.</b> 量规引导的证据一致性框架（REC）。</em>
</p>

---

## 核心设计

| 模块 | 说明 |
| --- | --- |
| **题目与来源上下文** | 将题目指令（≤128 词元）、阅读依赖题 **P3–P6** 的完整来源文本（256 词元重叠窗口、步长 192，保留全部窗口）与分项量规（≤192 词元）编码为评分查询 `q_{pk}`。 |
| **四分支多粒度表征** | 基于共享 RoBERTa-base 重叠窗口构建**句子**（`h_i`，词元均值池化）、**段落**（`g_j`，句间可学习注意力聚合）、有向**段间衔接**（`d_j = GELU(W_d [g_j; g_{j+1}; g_{j+1} - g_j] + b_d)`）以及**文档**（`z_{document,k} = W_{doc} v_n`，窗口 `[CLS]` 摘要注意力汇聚）四个分支。 |
| **稀疏证据选择与四分支门控** | 在 `{sentence, paragraph, transition}` 三个结构分支上采用 **Sparsemax** 稀疏匹配证据（文档分支不参与稀疏选择），经分项条件化四分支 Softmax 门控（归一化前屏蔽缺失或消融分支）融合后输入 `768 × 1536` 分项评分头。 |
| **两阶段 D/S/U 选择性修订约束** | 结合编辑路径与语篇上下文将修订记录划分为直接目标 **D**（Direct，`D*` 施加方向合页损失）、预期稳定 **S**（Stable，`S*` 施加容差 SmoothL1 稳定损失）以及可能连带变化的不确定项 **U**（Uncertain，Full REC 中不施加辅助损失）。 |
| **统一训练与检查点协议** | 固定 AdamW `lr = 2×10⁻⁵`、`λD = 0.30`、`λS = 0.10`、`SmoothL1 β = 1.0`，五个配对种子（`12, 22, 32, 42, 52`），最多 10 轮（早停耐心 2）。每折每种子严格依据源题目验证集的 **Prompt-macro QWK** 选择唯一检查点，统一用于静态评分、证据排序、门控权重与修订响应四项评测。 |

---

## 目录结构

```text
rec/
  config.py                 配置定义（固定 lr=2e-5、λD=0.30、λS=0.10 与统一 QWK 检查点）
  tokenization.py           句子/段落切分、作文与来源文本 256/192 重叠窗口编码
  data/
    dataset.py              数据加载、按原作文 ID 90/10 划分、D*/S*/U 资格掩码
    modifications.py        四类受控编辑家族及两阶段候选 D/S/U 映射规则
  models/
    rec.py                  四分支 REC、Rubric-Pooled 与 RoBERTa-MT 模型
    losses.py               原文评分损失与五种 D/S/U 一致性损失模式
    moose_adapter.py        用于 MOOSE + D/S/U 对照的 D/S/U 辅助损失适配器
  evaluation/
    metrics.py              题目/分项宏 QWK、归一化 MAE、AP+、nDCG、D/S/U 指标及 Bootstrap/t/Holm 推断
  trainer.py                AdamW 训练循环、早停与统一源题目验证 QWK 检查点选择
  checkpoint.py             检查点加载辅助函数（默认切换至 eval 模式）
scripts/
  prepare_data.py           原始数据转换脚本（支持可选 source_text）
  audit_data.py             数据量、可用分项与三粒度候选统计核查
  train.py                  八折留一题目训练脚本（覆盖 10 种核心配置与 4 项架构消融）
  evaluate.py               留出题目静态评分评测
  export_predictions.py     导出长表预测结果供配对统计推断
  statistical_analysis.py   留出题目配对 t 区间（df=7）、Bootstrap、符号翻转检验与 Holm 校正
  evidence_eval.py          24 分项—粒度组合 AP+ / nDCG 评测、门控权重、10,000 次 Bootstrap 与 Holm 校正
  behavior_eval.py          连续/离散口径 D/S/U 修订响应评测与配对 Bootstrap 置信区间
config/asapp.yaml           与冻结论文完全一致的默认配置
tests/test_core.py          全流程离线单元测试（无需下载预训练权重）
```

---

## 环境安装

```bash
pip install -r requirements.txt
```

---

## 数据获取说明

第三方原始作文与标注数据不随本仓库再分发，请按原数据集使用条款通过官方途径获取：
- **ASAP++ 分项评分标注**：<https://doi.org/10.63317/4pmfncubhk6c>
- **原始 ASAP 作文数据**：<https://www.kaggle.com/competitions/asap-aes>

---

## 训练与评测

**八折留一题目训练（Full REC，统一源题目验证 Prompt-macro QWK 检查点）：**

```bash
python scripts/train.py --config config/asapp.yaml     --data-dir data/asapp_plus --revision-pairs data/revision_pairs.json     --seed 12 --output-dir output/full_rec_s12
```

**运行独立证据排序评测（24 组合 AP+ / nDCG、门控权重、10,000 次 Bootstrap 与 Holm 校正）：**

```bash
python scripts/evidence_eval.py --config config/asapp.yaml     --data-dir data/asapp_plus --checkpoint output/full_rec_s12/fold_P1/model.pt     --test-prompt P1 --annotations data/evidence_annotations.json --baseline roberta_direct
```

**运行受控 D/S/U 修订响应评测（连续与离散口径）：**

```bash
python scripts/behavior_eval.py --config config/asapp.yaml     --data-dir data/asapp_plus --checkpoint output/full_rec_s12/fold_P1/model.pt     --test-prompt P1 --pairs data/revision_pairs.json
```

---

## 离线单元测试

```bash
PYTHONPATH=. python3 tests/test_core.py
```
