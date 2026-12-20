# 文件数据处理智能体（Streamlit 在线版）

Python 数据分析作业。把课上的**表格处理**和**中文文本分析**做成一个可以在浏览器里点着看的小应用，
已经部署在 Streamlit Community Cloud 上。

> 本项目由原来的 Tkinter 桌面版改造而来：界面层从 Tkinter 换成 Streamlit，
> 数据处理逻辑（`app/core/`）原样复用。

## 八个页面

| 页面 | 演示的知识点 |
| --- | --- |
| 项目总览 | 数据规模、技术栈、自检项 |
| ① 读取数据 | 编码（utf-8 / gbk）、dtype、初查五件套、loc/iloc/query、内存对比 |
| ② 数据清洗 | 去重 → 类型 → 缺失 → 异常，九步清洗报告 + dtype 对比 |
| ③ 合并与透视 | merge 前验键、行数膨胀演示、三维汇总、pivot_table、transform |
| ④ 读取性能 | 20 万行文件的四种读法：耗时 / 内存 / 结果一致性 |
| ⑤ 中文分词 | 清洗 → jieba → 去停用词 → 词频 → 词性 / TF-IDF / 共现 / 主题 |
| ⑥ 情感分析 | 0~1 打分 + 阈值判定、14 条人工标注对照、否定词处理、L3~L5 路线 |
| ⑦ 数据可视化 | 十种图，按数据类型选图形 |

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

浏览器打开 `http://localhost:8501`。

## 目录

```
app.py                 入口：页面配置、侧边栏导航
app/config.py          配色、路径、依赖探测
app/state.py           数据缓存（st.cache_data），避免每次交互重跑
app/viz.py             Plotly 图表层
app/views/             八个页面，每个页面只管摆控件
app/core/table_ops.py  读取、初查、清洗流水线、merge、透视、性能基准
app/core/texting.py    文件读写、清洗、分词、词频、TF-IDF、共现、主题
app/core/sentiment.py  情感打分、词典法、否定词、人工对照
app/core/data_gen.py   生成示例数据（固定随机种子，可重复运行）
data/                  小数据集（大文件在首次访问性能页时生成）
```

## 几个实现上的取舍

- **图表用 Plotly 而不是 matplotlib**：Streamlit Cloud 跑在 Linux 容器里，没有微软雅黑，
  matplotlib 画中文会变方块；Plotly 在浏览器渲染，中文零问题，还自带悬停数值。
- **20 万行大文件不进仓库**：11MB 的 CSV 推送和克隆都慢，改成首次访问性能页时按固定种子现场生成。
- **数据全部缓存**：`st.cache_data` 包住读取、清洗、关联三步，切换页面不会重复计算。
- **依赖可降级**：jieba / SnowNLP 没装上时自动退回内置分词和情感词典，页面不会崩。
