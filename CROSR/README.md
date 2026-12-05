# CROSR 信道编码开集识别对比实验

本实验将 Yoshihashi 等人的 Classification-Reconstruction Learning for Open-Set Recognition（CVPR 2019）移植到仓库中的 LLR 数据。对应本地原版的 `models/vggbtlladder.py`、`train_openmax_multilayer.py` 和 `eval/eval_openmax_z.py`。

## 运行

依赖 PyTorch、NumPy、SciPy、scikit-learn 和 h5py，现有的 `lyb_brcc` 环境包含这些依赖。在仓库根目录运行：

```bash
conda activate lyb_brcc
python -m CROSR.main --mode both
```

也支持 `python CROSR/main.py` 和 `--mode train`、`--mode eval`。默认自动选择 CUDA 或 CPU，可用 `--device cuda:0` 指定设备。默认已知目录为 `12dBknown_codes`，未知目录为 `1unknown_codes`，输出在 `CROSR/checkpoints1/`。

下面的命令以四个未知类为例，按当前 ARPL 和 MGPL 的粗标签分层方式运行。比较时各方法应使用同一数据目录、随机种子和分层方式。

```bash
python -m CROSR.main --mode both --stratify coarse \
  --unknown-dir '/data/project_lyb/Open data/matfile/4unknown_codes' \
  --save-dir CROSR/checkpoints4
```

切换到 `2unknown_codes` 或 `3unknown_codes` 可运行相应场景。单独评估时用同一个 `--save-dir`，并保持训练时的已知目录、种子和分层方式。完整参数见 `--help`。

## 实验口径

- 复用 `ChannelCodeDataset` 读取 MATLAB 文件，LLR 除以 32767。已知样本按 80%/10%/10% 划分，默认种子 42、按细标签分层，分类目标为粗标签。未知样本按 50%/50% 划分，只用测试半集计算最终指标。
- 模型使用 1D VGG 梯形编解码器，以交叉熵和 LLR 重构均方误差联合训练。分类及重构共同参与已知验证集模型选择。重构输出为线性层，以保留负 LLR。
- OpenMax 使用分类 logits 与三层展开后的重构瓶颈特征的全局最大池化向量。仅用分类正确的已知训练样本拟合各类中心及欧氏距离上尾，默认尾部长度 20。按原版 `eval_openmax_z.py` 对拼接向量归一化，再衰减已知类别概率并将剩余概率分配给未知类。默认用 SciPy 近似拟合 Weibull 上尾。装有 `libmr` 时可传 `--evt-backend libmr` 使用原版的 `fit_high`。
- 拒识阈值按已知验证样本的未知分数校准，默认保留至少 95% 的已知样本，可通过 `--known-recall` 调整。ACC 使用分类头的已知测试准确率。AUROC 使用未知概率，OSCR 基于 OpenMax 重标定后的已知预测与未知概率。Open ACC 和 Macro-F1 使用阈值拒识后的预测。以上五项指标均以百分数输出。

## 输出

| 文件 | 内容 |
| --- | --- |
| `best_model.pth` | 已知验证集损失最低的模型及切分信息 |
| `results/metrics.json` | 测试指标、校准阈值和实验设置 |
| `results/accuracy_curves/coarse_accuracy_data.csv` | 各已知类别在各 SNR 下的识别准确率 |
| `results/confusion_matrices/osr_confusion_matrix.csv` | 开集混淆矩阵计数 |

已知标签从 0 开始，`metrics.json` 中的 `known_classes` 按映射后标签顺序列出原始粗标签。
