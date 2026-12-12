# UCI 手写数字数据集

本目录保留 [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) 的两个原始数据文件，供离线复现。文件直接取自 [UCI 官方压缩包](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip)，未改动内容或行序。

| 文件 | 样本数 | 书写者数 | 用途 |
| --- | ---: | ---: | --- |
| `optdigits.tra` | 3,823 | 30 | 在此文件内划分训练集与验证集 |
| `optdigits.tes` | 1,797 | 13 | 冻结特征子集与训练策略后评估跨书写者表现 |

两个文件的书写者互不重合。原始表格没有书写者编号，训练文件内随机划分的验证集可能与训练集包含同一位书写者。直接比对全部 64 维输入向量，两个文件内部及文件之间均无完全相同的样本。

每行有 65 个逗号分隔的整数，无表头、无缺失值。原有 32 × 32 二值图按 4 × 4 的不重叠小块划分，前 64 列记录各小块内的前景像素个数，范围 0 至 16，可还原为 8 × 8 网格。最后一列是 0 至 9 的类别标签。按从 0 开始的列号计算，训练文件中第 0、39 列为常量，计算方差比时需避免零分母。

在仓库根目录使用 NumPy 读取训练文件。

```python
import numpy as np

rows = np.loadtxt("data/optdigits.tra", delimiter=",", dtype=np.int16)
X, y = rows[:, :64], rows[:, 64]
assert X.shape == (3823, 64)
```

## 校验与授权

每个文件的 SHA-256 值见 [SHA256SUMS](SHA256SUMS)。在本目录下运行 `sha256sum -c SHA256SUMS`，或在 PowerShell 运行 `Get-FileHash -Algorithm SHA256 -Path .\optdigits.*` 后逐项比对。

数据沿用 [Creative Commons 署名 4.0 国际许可协议](https://creativecommons.org/licenses/by/4.0/)。再分发时请保留来源、作者和许可信息，如有修改请注明。

数据引用：Alpaydin, E. & Kaynak, C. (1998). *Optical Recognition of Handwritten Digits* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49).

UCI 所列原始研究：Kaynak, C. (1995). *Methods of Combining Multiple Classifiers and Their Applications to Handwritten Digit Recognition*. MSc thesis, Boğaziçi University.
