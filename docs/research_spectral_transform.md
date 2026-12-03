# OneTrans 谱变换的任务相关性与下一轮对照

## 现有结果的边界

OneTrans 在旧 checkpoint 上的固定 α 和表示融合都曾得到小幅正向 AUC。exp4_2 固定 α 约为 0.707 时，测试 AUC 平均增加 0.000339。exp4_3 连续表示融合增加 0.000425。exp_5_2 的全局 α 约为 0.711，测试 AUC 平均减少 0.000312。与此同时，α=1 对照的 AUC 从 0.78850 变为 0.78343，末层前的原始 NER 从 0.344 变为 0.446。两轮预训练 checkpoint 与训练协议均有变化。现有证据支持“这些方案的收益依赖设置”，也支持“NER 不能充当排序性能的选择指标”。[exp4_2](../results/metrics/summary_exp_4_2.json) · [exp4_3](../results/metrics/summary_exp_4_3.json) · [exp_5_2 OneTrans 汇总](/Users/york/Downloads/summary_exp_5_2_1k_onetrans_cuda_mb512.json)

## 可借鉴的一手研究

- Yan 等在 Transformer 激活上用 SoftDecay 改变奇异值，并在变换后尽量保持最大奇异值，测量原特征空间的局部邻域是否保留。报告的增益来自文本相似度和 GLUE 任务。对 OneTrans 的启发是同时测谱形和几何扰动，分开检查强度与实际排序收益。[Yan 等，UAI 2022](https://proceedings.mlr.press/v180/yan22b.html)
- Ding 等对 Transformer 的各向同性校准方法做了实验比较，发现提升在模型和任务之间缺乏一致性。Ait-Saada 与 Nadif 在文本聚类中发现，各向异性对其考察的方向和距离表现力影响有限。这些结果为设计对照提供依据，KuaiRand 的排序表现由本项目的实验检验。[Ding 等，2022](https://aclanthology.org/2022.insights-1.1/) · [Ait-Saada 与 Nadif，ACL 2023](https://aclanthology.org/2023.acl-short.103/)
- Bair 等的监督主成分先按特征与标签的关联筛选预测变量，再进行 PCA。Molchanov 等用梯度和泰勒展开度量 CNN 滤波器的重要性。这两项工作支持用任务响应筛查方向的思路。可在 CTR 上直接验证每个谱段的小幅增益扰动，测量点击与未点击样本的分数间隔变化。[Bair 等，JASA 2006](https://web.stanford.edu/~hastie/Papers/spca_JASA.pdf) · [Molchanov 等，CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Molchanov_Importance_Estimation_for_Neural_Network_Pruning_CVPR_2019_paper.html)
- SVDiff 用固定奇异向量下的少量奇异值参数做扩散模型微调。它为低维、有结构的可学习变换提供先例。SVDiff 的对象是权重矩阵，OneTrans 这里调整的是历史激活，两者的实验结论各有适用范围。[Han 等，ICCV 2023](https://arxiv.org/abs/2303.11305)

## 实验建议

1. **先做同底座复现。** 在新 OneTrans checkpoint 上，复用同一 α=1 对照，补跑旧固定 α 约 0.707、旧连续融合以及可学习单 α。三种方法共享划分、谱校准规则、精度、末层可训练集合和步数。若资源允许，在旧 checkpoint 上交叉重复。这样能区分预训练表示的敏感性与微调方法的差异。
2. **做强度匹配的谱段探针。** 在训练期校准数据上固定基底和读出，按奇异值水平分成少量可复用的谱段，对每段做对称的小幅增益和衰减。用配对 AUC 或正负样本排序损失判断方向与符号，再在独立时间切分验证稳定性。可顺带报告 NER、激活 RMS、K/V 的尺度和历史 token 邻域保留率。现有 α 幂变换保留奇异值之和，而居中激活 RMS 由奇异值的平方和决定。额外控制居中激活的尺度，能区分几何改变和整体缩放。
3. **优先训练小型谱残差。** 沿用固定历史激活基底，只学 3 到 4 个谱段的有界增益，起点是恒等映射，允许增强或衰减并限制偏离，保留极小奇异值方向。第一轮每个 backbone 只学一组全局增益。对照包括 α=1、等范数的标量缩放、同参数预算和约束的随机正交基底残差。若真实基底有可复现优势，下一轮再由目标与历史表示生成小幅条件残差，并用打乱验证样本分配的贡献。

使用本地 exp5 的三种子校准谱计算，固定 α=0.5 使居中参考激活的 RMS 相对 α=1 变为 HyFormer 的 0.532、MixFormer 的 0.747、EST 的 0.417、TokenFormer 的 0.660。固定 α=0.125 时四值为 0.426、0.661、0.301、0.588。这些比率由校准奇异值的平方和推算，直接表明变换同时改变尺度，尺度对排序的贡献仍需消融。[谱变换定义](../src/models/spectral_transform.py) · [exp5 运行文件](../results/runs/)

选择方案时用验证集上的配对指标，确认结果用新的时间留出数据。逐种子差异用于观察训练变异，取得逐曝光预测后可按用户重抽样估计测试样本不确定性。
