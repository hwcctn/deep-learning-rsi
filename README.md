# 验证反馈能让特征选择器变得更好吗

深度学习课程的最小 RSI 实验。将 [UCI Optdigits](data/README.md) 的 64 个图像区域缩减至 16 个，使用从头训练的 MLP 评价候选。唯一跨轮更新的决策状态是特征选择器的 64 个采样权重。实验比较相同搜索预算下候选质量如何变化、最终子集能否迁移到新书写者。

**主要发现**　反馈的收益随起点而变。各列等权时，自适应组比冻结组平均高 1.69 个百分点。按训练集 ANOVA 排名提高部分特征的初始权重后，自适应组比同起点冻结组低 0.27 个百分点。直接取 ANOVA 前 16 列仍然是本实验中平均测试准确率最高的 16 维方案（88.50%）。

## 补充实验　起点更好时反馈还有多少作用

原实验中，简单的单列排序超过了迭代搜索。为检验这一差距和初值的关系，[补充实验](prior_protocol.md) 把训练集 ANOVA 前 16 列的初始权重设为 0.625，其余设为 0.125。每种初值各运行冻结、自适应两组，每组每个种子仍只评价 80 个候选。冻结组维持各自的起点，四组都保留真实验证成绩最高的子集。

| 初值 | 更新策略 | 首轮候选验证均值 | 末轮候选验证均值 | 最终子集验证均值 | 测试均值 ± 样本标准差 |
| --- | --- | ---: | ---: | ---: | ---: |
| 均匀 | 冻结 | 78.76% | 78.64% | 87.97% | 84.85% ± 1.32% |
| 均匀 | 自适应 | 78.76% | 86.73% | 91.30% | 86.54% ± 1.54% |
| ANOVA | 冻结 | 86.08% | 85.62% | 91.81% | 87.96% ± 1.28% |
| ANOVA | 自适应 | 86.08% | 88.04% | 92.60% | 87.70% ± 2.03% |

![按种子配对比较两种初始权重下的反馈增益](results_prior/feedback_gain.svg)

按种子先计算自适应减冻结的测试准确率差，再汇总未舍入的差值。均匀起点下平均为 +1.69 个百分点（标准差 2.44，8 胜 2 负），ANOVA 起点下为 −0.27 个百分点（标准差 2.27，3 胜 7 负）。两种反馈增益之差为 −1.96 个百分点（标准差 2.89）。ANOVA 起点下，种子 0 的自适应组多识别对了 88 个测试样本，种子 3 却少识别对了 41 个。平均差很小，不能据此断言反馈必然有害。

ANOVA 起点下，反馈使最终子集的平均验证准确率提高了 0.79 个百分点，这项优势没有延续至测试集。实验沿用已经看过的官方测试集，属于探索性复查。10 次运行共用测试样本，不能当成 10 个独立数据集。更新公式始终固定，实验能检验任务内的策略变化，无法证明系统能自主改写学习算法。

### 复现与核对

安装下节依赖后，用对应虚拟环境的 Python 执行以下命令。前两条可单独运行，直接回放已存的 400 轮记录并核对原版。完整复跑使用新目录。

```sh
python -m unittest -v
python audit_prior.py results_prior --baseline results
python prior.py --out replication_prior --stage search
python prior.py --out replication_prior --stage evaluate
python audit_prior.py results_prior --compare replication_prior
python plot_prior.py replication_prior
```

[prior.py](prior.py) 仅在训练子集上排序，所有选择写入磁盘后才读取测试数据。两组均匀对照全部重新训练，并与原版逐轮核对。四组共运行 3,200 次候选训练，其中 1,600 次复现原对照。另有 40 次最终复训。可用 `python prior.py --out scratch/one --seeds 0` 演示单个种子，配对图使用完整的 0 至 9 号种子。

- [逐轮日志](results_prior/trace.jsonl) 与 [轮次统计](results_prior/rounds.csv) 记录两种起点、候选和权重。mean_overlap 是当轮候选平均包含多少个训练集 ANOVA 前 16 列。
- [测试前选择](results_prior/choices.json) 保存验证行号、训练集排序选出的 16 列与最终子集。[搜索清单](results_prior/manifest.json) 和 [评测校验值](results_prior/evaluation.json) 分别检查两个阶段的文件。
- [完整结果](results_prior/summary.csv) 含验证和测试的分子分母。[核验脚本](audit_prior.py) 检查两组起点内的首轮一致性、回放控制器并计算配对差。复现原始得分需要重新训练。

## 从空环境复现

使用 Python 3.12 和 NumPy 2.3.5。数据随仓库提供，安装依赖后可离线运行，无需 GPU 或 API 密钥。下面以 Windows PowerShell 为例，在已安装 Python 的环境执行。

```powershell
git clone https://github.com/hwcctn/deep-learning-rsi.git
cd deep-learning-rsi
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe audit.py results
.\.venv\Scripts\python.exe run.py --out replication
.\.venv\Scripts\python.exe audit.py results --compare replication
.\.venv\Scripts\python.exe plot.py replication
```

macOS 或 Linux 下在克隆后的根目录执行以下命令。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v
.venv/bin/python run.py --out replication
.venv/bin/python audit.py results --compare replication
.venv/bin/python plot.py replication
```

运行程序要求输出目录尚不存在，以免覆盖旧记录。重跑可换成 replication2 等新名字。仅演示一个种子时，使用下列分阶段命令。此处的 python 代表装好依赖的解释器。

```sh
python run.py --out scratch/demo --stage search --seeds 0
python run.py --out scratch/demo --stage evaluate
python audit.py scratch/demo
```

第一条只读训练文件。第二条检查搜索文件哈希，读取已保存的种子与子集，再载入测试文件。第三条依据记录的正确数重放决策并核算统计量。**回放不会重新训练模型**。核验原始分数请完整重跑再比较。原环境两次完整运行的四份结果文件逐字节一致。不同 BLAS、CPU 或 NumPy 版本下，浮点差异可能改变分数或后续候选。若严格比较失败，可分别对两个目录运行 audit.py，先找出 trace.jsonl 第一条不同记录，再比较分组统计。

## 一轮如何改变下一轮

1. [controller.py](controller.py) 给每维初始权重 0.25。对 log(权重) 加独立 Gumbel 扰动，取分数最高的 16 维，每轮得到 8 个子集。权重表示相对偏好，不能直接当成入选概率。
2. [model.py](model.py) 将每个候选送入单隐层 32 单元 ReLU 网络，Adam 学习率 0.01，训练 8 个 epoch，批大小 256。每个种子共享训练划分、按原特征编号对应的初始权重和小批次顺序。模型之间不继承已训练参数。
3. 自适应组按验证正确数选前两名。令 f 为某特征在两者中的出现比例，下一轮权重为 clip((旧权重 + f) / 2, 0.02, 0.98)。冻结组权重不变。打乱组只把反馈与子集的对应关系打乱。三组都按真实验证成绩保留迄今最佳，平分时保留先出现者。
4. [run.py](run.py) 将此过程重复 10 轮，外层不接收测试反馈。所有种子的子集保存完毕后，才在原训练划分上复训并评估新书写者。详见[实验方案](protocol.md)。

**可手算的例子**　[完整日志](results/trace.jsonl) 第一行的 8 个正确数是 622、600、599、635、607、535、606、643，分母 763。按从零开始的编号，第 7、3 号候选胜出。特征 35 同时出现在两者中，权重升为 0.625，特征 10 只出现一次，升为 0.375，特征 1 缺席，降为 0.125。下一行 before 应与上一行 after 相同。运行单测 test_feedback_intervention 可把同一批的反馈顺序反转并观察下轮的差别。

## 原实验结果

官方训练文件含 3,823 个样本，按类划分为 3,060 个训练样本和 763 个验证样本。官方测试文件含 1,797 个样本，书写者与训练文件不同。每组每个种子搜索 80 个子集，共 2,400 个候选。下表均值和样本标准差按种子 0 至 9 汇总。

| 方法 | 维度 | 验证准确率 | 测试准确率 ± 标准差 | 平均 Jaccard |
| --- | ---: | ---: | ---: | ---: |
| 单次随机 | 16 | 80.59% | 77.32% ± 4.53% | 0.143 |
| 冻结采样 | 16 | 87.97% | 84.85% ± 1.32% | 0.211 |
| 打乱反馈 | 16 | 87.21% | 83.17% ± 1.88% | 0.181 |
| 自适应采样 | 16 | 91.30% | 86.54% ± 1.54% | 0.243 |
| ANOVA | 16 | 91.94% | 88.50% ± 0.73% | 0.935 |
| 全特征 | 64 | 96.20% | 93.83% ± 0.41% | 1.000 |

![当轮候选均值和历史最高验证准确率的变化](results/learning.svg)

冻结组的历史最佳验证准确率从 85.54% 升到 87.97%，新候选均值却从 78.76% 变成 78.64%。自适应组的新候选均值从 78.76% 提高到 86.73%。打乱组末轮均值为 78.41%。比较这三条轨迹，有助于区分多试几次和改变提议策略的作用。

![最终特征子集在网格中的选择频次](results/selection.svg)

稳定性按 10 个子集间 45 对交集大小除以并集大小再取平均。种子 4 中，自适应组的验证准确率比冻结组高 3.93 个百分点，测试却低 0.78 个百分点。共享测试集、多次查询验证集及不同书写者带来的偏移，都限制了结论的外推。完整数据保留了未改善和反转的轮次。

## 核验入口

| 文件 | 核验内容 |
| --- | --- |
| [manifest.json](results/manifest.json) | 配置、环境版本、源文件与搜索文件的 SHA-256 |
| [trace.jsonl](results/trace.jsonl) | 每行一轮，共 300 行。masks 是候选编号集合，correct 是真实答对数，feedback 是控制器收到的计数，elite 是从 0 开始的索引。冻结组的 elite 仅用于记录 |
| [rounds.csv](results/rounds.csv) | 每轮候选平均分、截至该轮的最佳分、对应子集和轮内互异候选数 |
| [choices.json](results/choices.json) | 各种子验证行号与测试前冻结的 6 组子集 |
| [summary.csv](results/summary.csv) | 60 行独立复训结果，含特征、验证与测试的分子分母 |
| [audit.py](audit.py) 与 [test_rsi.py](test_rsi.py) | 日志回放、配对统计、反馈干预、划分隔离及预算测试 |

Git 历史记录实现和评测阶段，算法的实际迭代证据保存在上表文件内。项目使用 AI 辅助编写代码和整理分析。数据来源与再分发许可见 [data/README.md](data/README.md)。
