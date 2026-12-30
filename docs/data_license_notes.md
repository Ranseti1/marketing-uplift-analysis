# 数据来源与使用范围 · Data & rights

原始研究由 Kevin Hillstrom（MineThatData）发布，见 [2008 年 3 月 20 日的挑战说明](https://blog.minethatdata.com/2008/03/)，标题为 The MineThatData E-Mail Analytics And Data Mining Challenge。本仓库是 Ranseti1 的独立分析，与数据提供者无隶属或背书关系。

## 数据获取
分析采用 [scikit-uplift 的 Hillstrom v1 发布包](https://github.com/maks-sh/scikit-uplift-data/releases/tag/hillstrom-v1)，参见[字段说明](https://www.uplift-modeling.com/en/latest/api/datasets/fetch_hillstrom.html)。上游压缩文件名是 `hillstorm_no_indices.csv.gz`，本地下载脚本将其保存为 `hillstrom_no_indices.csv.gz`。压缩文件的 MD5 为 `a68a81291f53a14f4e29002629803ba3`，仅用于版本核对。

原始发布说明邀请分析数据。本次核查未找到明确许可再次分发客户明细的条款。请从上游自行获取数据并核对适用条件。仓库不附原始客户记录、客户级分组索引、预测、推荐名单、数据库或训练后的模型。请勿尝试重新识别个人。报告中的成本及利润均为假设情景下的离线估计。

## 授权范围
[MIT](../LICENSE) 适用于 Ranseti1 编写的分析、建模及测试代码，包括 Python、SQL 和 Notebook 中的原创代码。该授权不覆盖第三方数据、依赖库、报告、幻灯片、图表及作品集文稿。作品集材料不在此另行授予转载许可。

Original analysis, modeling and test code by Ranseti1 is MIT-licensed. The MIT license does not cover the Hillstrom dataset, third-party dependencies, reports, figures, slides or portfolio prose. No license to redistribute third-party data is granted here. Obtain the dataset from the upstream source and check its terms. No endorsement by the data provider is implied.
