### 新查文献与本版设计

| 文献 | 查证内容与设计关系 |
|---|---|
| [Schulte im Walde 等，2016](https://aclanthology.org/S16-2020/) §4.1–4.2 | 英德复合词用整词与修饰语、中心语各自的余弦相似度估计组合性。V17 保留独立角色通道。 |
| [Miletić 等，2025](https://aclanthology.org/2025.findings-acl.566/) §4、§6.1 | 比较独立成分、同成分词族和整词的表示。在其历时相关性任务中，哪一类上下文帮助最大取决于语言与表示。V17 把同族与语义分别对照。 |
| [The ‘aftermath’ of compounds，2025](https://aclanthology.org/2025.ijcnlp-srw.27/) §4.1、§5 | 在英语心理语言学标注上比较静态词向量与 BERT，提示通用上下文化表示的效果取决于所测的透明度维度。 |
| [Scholivet 等，PARSEME 2.0，2026](https://aclanthology.org/2026.mwe-1.33/) §2.2、§5.2 | 将保留句义的改写与形式相近的干扰项区分；此思路适合后续显式释义对照，当前先做成本更低的成分语义检验。 |
| [Wang 等，Multilingual E5，2024](https://arxiv.org/abs/2402.05672) §2 | 多语对比式预训练及有监督微调，支持用同一冻结嵌入器编码英德文本。论文未测试本任务。 |
| [Gorishniy 等，TabR，ICLR 2024](https://openreview.net/pdf?id=rhgIgTSSxW) §3 | 回归可从表示相似的训练样本借用标签。V17 借用该原则，使用正则化核回归以控制本项目的样本量与计算成本。 |

### 本机类型探针

使用官方数据中的全部 905 个名词复合词，实际编码 1,656 个唯一字符串。以下是五次目标互斥切分中逐设置 Spearman 的平均，受同一数据集的重叠切分限制，仅用于诊断类型通道。

| 目标范围与设置 | 同成分词形 | 词形 + 真实语义 | 词形 + 置乱语义 |
|---|---:|---:|---:|
| 英语修饰语 | 0.402 | 0.554 | 0.194 |
| 英语中心语 | 0.502 | 0.605 | 0.258 |
| 德语修饰语 | 0.231 | 0.392 | 0.103 |
| 德语中心语 | 0.722 | 0.757 | 0.634 |
| 英语修饰语（训练未见） | 0.254 | 0.470 | 0.019 |
| 德语修饰语（训练未见） | 0.197 | 0.374 | 0.008 |

五个切分中真实语义的四设置均值都高于两组对照。该结果支持未见修饰语的语义迁移假设。云端全量以例句级官方分数判断融合是否有效。

### 运行方式

- 本地用 `COMPARTMENT_SMOKE=1 COMPARTMENT_NO_CJK=1 HF_HUB_OFFLINE=1 COMPARTMENT_HF_MODE=cache` 执行整个 notebook。需要本机 Hugging Face 缓存中已有 XLM-R tokenizer 和 mE5 large 权重。
- Kaggle 上传这个 notebook，挂载 `kintsugi0v0/compartment-data`，启用 Internet，选择 GPU T4 ×2，选择 Save & Run All。全量会校验四个训练 TSV 的指纹，以及 7,934 训练行和 1,891 验证行的切分锚点。
- 结果位于 `outputs/v17/`。其中 `official_scores.csv` 为四个对照的六设置成绩，`paired_bootstrap.csv` 为配对区间，`type_diagnostics.csv` 为逐切分类型结果，`verdict.json` 记录采纳门。
