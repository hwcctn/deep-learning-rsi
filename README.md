# 验证反馈能让特征选择器变得更好吗

深度学习课程的最小 RSI 实验。每个子集从 64 列中选出 16 列，分类器从头训练。内层根据验证反馈更新各列的采样权重。第四项实验增加外层学习，根据过去任务的记录，决定新任务每轮 8 个候选中有几个应当均匀抽样。前两项实验用 [UCI Optdigits](data/README.md) 检查所选特征能否迁移到新书写者，第三项用异或任务区分首次发现和重复选中。

**手写数字实验**　反馈的收益随起点而变。各列等权时，自适应组比冻结组平均高 1.69 个百分点。按训练集 ANOVA 排名提高部分特征的初始权重后，自适应组比同起点冻结组低 0.27 个百分点。直接取 ANOVA 前 16 列仍然是手写数字实验中平均测试准确率最高的 16 维方案（88.50%）。

## 第四项实验　能否从旧任务学会分配探索次数

第三项实验每轮固定用 4 个名额做均匀抽样。第四项让控制器在 0、4、8 之间选择，把剩余名额留给按权重抽样。开发任务分 4 批，每批 8 个种子，每个种子生成一项异或任务和一项九列多数表决任务。每批之后由程序拟合一棵最多分裂一次的决策树，下一批用刚学到的规则搜索。每个新任务都将 64 个权重重置为 0.25，只迁移选择名额的规则。详见[方案和预算](quota_protocol.md)。

### 更新规则及其证据

控制器只需知道截至上轮最高的验证正确数，以及上轮 8 个候选子集两两交集大小之和。开发期间，程序在同一状态下测量三种选择各能把最高正确数提高多少。只有预先选定的那组结果能进入本任务的后续搜索，其余结果在批末才用于更新决策树。任务类型和真实目标列不进入决策树。

例如[开发日志](results_quota/development.jsonl)第 12 行，种子 100 的表决任务第 2 轮，原纪录是 373。按 4、0、8 次均匀抽样的顺序，三个方案本轮分别达到 395、405、395。日志中的 `gains` 为 [22, 32, 22]。本轮按第一批的固定规则用 4 次，下一轮的起点仍是 395。未采用的 405 提供了比较策略的依据。

| 累计开发任务 | 判定条件 | 条件成立时的均匀次数 | 其余情况 | 同一批新任务的测试均值 |
| ---: | --- | ---: | ---: | ---: |
| 0 | 固定 | 4 | 4 | 90.019% |
| 16 | 交集之和 ≤ 111 | 0 | 8 | 89.217% |
| 32 | 最高正确数 ≤ 370 | 8 | 0 | 91.805% |
| 48 | 最高正确数 ≤ 370 | 8 | 0 | 91.805% |
| 64 | 最高正确数 ≤ 365 | 8 | 0 | 91.725% |

右列是主实验完成后追加的[历史版本回测](results_quota/history/summary.csv)。第二和第三批的决策相同，复用同一条轨迹。第四批沿用为主结果，即使它比第二批略低。学习次数增加并不保证新任务上逐批变好。

### 在新任务上重新开始

开发种子为 100 至 131，评估种子为 200 至 249。新任务每组均只有 80 次候选训练。首轮权重相同，以下策略从第二轮开始有区别。异或任务中两列取值不同则标签为 1，表决任务中九个目标特征至少五个为正则标签为 1。

| 每轮均匀抽样次数 | 异或测试均值 | 表决测试均值 | 两类等权均值 |
| --- | ---: | ---: | ---: |
| 固定 0 次 | 91.104% | 84.020% | 87.562% |
| 固定 4 次 | 99.017% | 81.021% | 90.019% |
| 固定 8 次 | 100.000% | 77.426% | 88.713% |
| 学得的规则 | 99.997% | 83.452% | 91.725% |

表中百分比直接用[原始正确数和样本量](results_quota/summary.csv)计算，最后保留三位小数。学习组在异或任务的 102400 个测试样本中错分 3 个。

![两类任务中每轮采用不同探索次数的种子比例](results_quota/quota.svg)

最终规则在验证纪录不超过 365/512 时全部均匀抽样，超过后全部按权重抽样。纪录不会下降，所以每个任务至多从均匀切到加权一次。种子 200 的异或任务前三轮纪录依次为 276、276、512，从第四轮切换。相同输入的表决任务首轮已达到 368，第二轮就切换。

同一种子的两类任务使用相同输入，先将两种任务的差值等权平均，再按 50 个种子统计。学得的规则比固定 4 次的均值高 1.706 个百分点，配对差样本标准差 4.198，中位数 0.281，31 胜 19 负。逐一去掉任一种子后，平均差在 1.234 至 1.840 个百分点之间。异或任务中 48 次打平，差异集中在种子 236（多答对 1007 个）和 231（少答对 3 个）。表决任务的配对均值提高 2.431 个百分点，仍低于固定 0 次的测试均值。

看开发记录，超过 365 的 236 个异或状态里三种动作的增益全为零。高分支选加权抽样的依据来自表决任务。当前规则依赖验证集规模和任务分布，不能据此推断它适用于任意任务。算法允许自动调整阈值、依据和名额，候选动作、学习目标和程序本身仍然固定。

### 复现第四项实验

在仓库根目录使用 Python 3.12 和 requirements.txt 指定的 NumPy。前四条命令可直接核验公开记录。完整复跑从新建目录开始，`--workers 4` 可去掉以串行运行。

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python audit_quota.py results_quota
python checkpoints.py results_quota --audit
python quota.py --out replication_quota --workers 4
python audit_quota.py results_quota --compare replication_quota
python checkpoints.py replication_quota --workers 4
python checkpoints.py results_quota --compare replication_quota
python plot_quota.py replication_quota
```

- [主程序](quota.py)可按 `--stage learn`、`--stage search`、`--stage evaluate` 顺序对同一个新目录分步执行。开发阶段 640 轮、9728 次候选训练。新任务主比较 4000 轮、32000 次候选训练和 400 次最终复训。[追加回测](checkpoints.py)另有 2000 轮、16000 次候选训练和 200 次最终复训。
- [学习器](quota_policy.py)拟合规则，[四次更新](results_quota/policies.json)记录判定字段、阈值和分支选择。每批用到的历史状态数不同，gain 的原始总和不能直接比较。
- [每轮统计](results_quota/rounds.csv)、[测试前选择](results_quota/choices.json)及[测试记录](results_quota/summary.csv)分别保存配额、子集与正确数。uniform_slots 只合计第 2 至 10 轮，共有 72 个可分配名额。每轮的 state 是决策前信息，overlap 在 rounds.csv 中为本轮生成后的交集之和。
- [核验脚本](audit_quota.py)用已记录分数回放权重、重新拟合历次规则、核对文件摘要与配对条件。核验原始得分需要独立训练。[干预测试](test_quota.py)分别检查未选中的分数能否影响任务内状态，以及只将最高分从 365 改为 366 时下轮候选会怎样变化。

## 第三项实验　反馈能帮我们找到第一对有用特征吗

用 50 个独立生成的二分类任务检验一件事。若目标取决于两列的异或，单看其中任何一列都无法预测标签，选择器能否把两列一起选进来？把同时包含这两列称为命中。三组都从均匀权重出发，各有 80 次机会。混合组每轮保留 4 次均匀抽样，另 4 次用更新后的权重抽样，全部 8 个候选共同参与更新。三组都按验证正确数取最优。详见[实验方案](xor_protocol.md)。

| 策略 | 至少命中过一次 | 第 10 轮命中数 | 最终子集含两列 | 测试均值 ± 样本标准差 |
| --- | ---: | ---: | ---: | ---: |
| 冻结 | 48/50 | 24/400 | 48/50 | 97.97% ± 10.04% |
| 自适应 | 41/50 | 180/400 | 41/50 | 91.00% ± 19.39% |
| 混合 | 49/50 | 89/400 | 49/50 | 98.98% ± 7.19% |
| 训练集 ANOVA 排名前 16 列 | 单次排序 | 无迭代 | 1/50 | 50.78% ± 7.17% |

![按任务统计的累计发现比例和每轮候选命中比例](results_xor/discovery.svg)

**为什么自适应组末轮命中率最高，最终成绩却最低？** 三组第一轮的候选完全相同。首轮就找到目标的 16 个任务中，后面 9 轮每组各生成 1,152 个候选。冻结、自适应和混合组分别命中 71、482、180 个，但这 16 个任务的最终测试正确数逐一相同。在首轮没有找到的 34 个任务中，后续分别有 32、25、33 个任务找到目标。自适应组在已解任务中反复命中，尚未解决的任务却更容易错过目标。所有命中过的任务最终都选中了含两列的子集。

按相同种子比较，混合组比自适应组平均高 7.98 个百分点（10 胜 39 平 1 负），比冻结组高 1.01 个百分点（1 胜 48 平 1 负）。后一个差值几乎全来自种子 13。种子 32 中只有自适应组找到两列。实验没有证明混合策略普遍优于均匀抽样，也不能用异或任务直接解释手写数字上的差距。

### 如何查验一次反馈的作用

打开[混合组日志](results_xor/mixed.jsonl)第 137 行。种子 13 的目标列为 28 和 47。第 7 轮编号为 7 的候选首次命中，验证正确数为 512，列 28 的权重从 0.02 升到 0.26。第 8 轮又命中一次。运行下方第 2 条命令，只在内存中把 512 改成 250，其他反馈和随机扰动保持不变。列 28 的权重留在 0.02，第 8 轮前 4 个均匀候选不变，后 4 个候选中原有的一次命中消失。改分只用于检验控制器，没有进入任何统计结果。

使用 Python 3.12 和 requirements.txt 中的 NumPy，在仓库根目录执行。前两条回放现有数据，随后两条完整复训。可去掉 `--workers 4` 改成串行。每次复跑使用一个尚不存在的目录。

```sh
python audit_xor.py results_xor
python -m unittest test_xor.InteractionTests.test_seed13_intervention
python xor.py --out replication_xor --workers 4 --stage search
python xor.py --out replication_xor --stage evaluate
python audit_xor.py results_xor --compare replication_xor
python plot_xor.py replication_xor
```

[搜索程序](xor.py)与[二分类网络](xor_model.py)共完成 12,000 次候选训练，另有 200 次最终评估训练。控制器只用验证正确数。每种子独立生成 2,048 个训练样本、512 个验证样本，全部子集选定后再生成 2,048 个测试样本。原始选择、候选训练和最终评估分开保存。

- [冻结](results_xor/frozen.jsonl)、[自适应](results_xor/adaptive.jsonl)、[混合](results_xor/mixed.jsonl)各 500 轮。before、after 为更新前后的权重，masks 为子集，correct 为验证正确数，elite 为前两名的编号，从 0 开始。
- [轮次统计](results_xor/rounds.csv)中的 hits 是当轮 8 个候选中的命中数。[测试前选择](results_xor/choices.json)保存真实列号及各组选择。[最终评估](results_xor/summary.csv)中的 first_hit 为首次命中轮次，失败留空。单次排序不记录轮次。
- [审计脚本](audit_xor.py)检查种子配对、混合组的均匀候选、控制器决策、训练集排序、最终选择及统计表。搜索和测试的校验值分别见 [manifest.json](results_xor/manifest.json) 和 [evaluation.json](results_xor/evaluation.json)。原始分数要靠独立复训验证。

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
