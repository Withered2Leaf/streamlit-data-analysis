# -*- coding: utf-8 -*-
"""页面⓪：项目总览。"""
from __future__ import annotations

import streamlit as st

from app import state
from app.core import sentiment, texting


def render() -> None:
    st.title("文件数据处理智能体")
    st.caption("Python 数据分析作业 · Streamlit 在线版 · pandas 表格处理 / jieba 中文分词 / 情感分析 / Plotly 可视化")

    orders, users, products = state.base_tables()
    clean, report = state.cleaned()
    removed = sum(int(x) for x in report["影响行数"].head(3) if str(x).lstrip("-").isdigit())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("订单原始行数", f"{len(orders):,}")
    k2.metric("清洗后行数", f"{len(clean):,}")
    k3.metric("用户 / 商品", f"{len(users)} / {len(products)}")
    k4.metric("中文分词引擎", "jieba" if texting.HAS_JIEBA else "内置")

    st.markdown("---")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown("### 这个应用做了什么")
        st.markdown(
            "把课上的**表格处理**和**中文文本分析**串成一条完整链路，"
            "每个页面演示一个知识点，点控件就能看到结果和结论：\n\n"
            "1. **读取数据** — 编码判断、dtype、初查五件套、loc/iloc/query、内存对比\n"
            "2. **数据清洗** — 去重 → 类型 → 缺失 → 异常，九步留痕，每步都有依据\n"
            "3. **合并与透视** — merge 前先验键，演示行数膨胀，三维汇总 + pivot_table\n"
            "4. **读取性能** — 20 万行文件的四种读法，耗时 / 内存对照\n"
            "5. **中文分词** — 清洗 → jieba → 去停用词 → 词频 → 词性 / TF-IDF / 共现\n"
            "6. **情感分析** — 0~1 打分，14 条人工标注对照，错在哪、怎么改\n"
            "7. **数据可视化** — 十种图，按数据类型选图形")
    with c2:
        st.markdown("### 技术栈与实现要点")
        st.markdown(
            "- **Streamlit**：把原来的 Tkinter 界面换成 Web，`st.cache_data` 缓存读取与清洗结果\n"
            "- **pandas**：全部数据处理逻辑复用自 `app/core/`，与分析有关的一行没改\n"
            "- **Plotly**：图表在浏览器渲染，不依赖服务器字体（这正是换掉 matplotlib 的原因）\n"
            "- **jieba / SnowNLP**：装了就用，没装自动降级，页面不会崩")
        st.markdown("### 数据从哪来")
        st.markdown(
            "3000 行订单 + 用户表 + 商品表，**故意埋了脏数据**："
            "重复行、主键重复、`￥1,299.00`、`N/A`、三种日期写法、P017 重复商品、12800 的离群值。"
            "干净的现成数据集演示「清洗」时没东西可洗，自己造的脏数据每一类都对应一个处理动作。")

    st.markdown("---")
    st.markdown("### 快速自检")
    checks = [
        ("订单表能否用 GBK 读出正常中文", "正常" if len(orders) > 1000 else "异常"),
        ("金额列是否仍是文本（应为 object）", str(orders["amount"].dtype)),
        ("清洗是否删掉了重复行", f"-{len(orders) - len(clean)} 行"),
        ("jieba 是否可用", "可用" if texting.HAS_JIEBA else "降级为内置分词"),
        ("SnowNLP 是否可用", "可用" if sentiment.HAS_Snownlp() else "降级为词典法"),
    ]
    st.dataframe([{"检查项": a, "结果": b} for a, b in checks],
                 width="stretch", hide_index=True)

    st.info("左侧切换页面，每个页面都是一个独立的知识点；顶部的「重建示例数据」会按固定种子重新生成，结果可复现。")
