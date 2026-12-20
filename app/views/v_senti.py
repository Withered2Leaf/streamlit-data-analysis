# -*- coding: utf-8 -*-
"""页面⑥：情感分析。"""
from __future__ import annotations

import streamlit as st

from app import viz
from app.core import sentiment


@st.cache_data(show_spinner=False)
def _comments():
    return sentiment.analyze_comments()


def render() -> None:
    st.subheader("⑥ 情感分析：0.4 / 0.6 两条线")

    if "stext" not in st.session_state:
        st.session_state["stext"] = sentiment.SAMPLES[0][1]

    st.markdown("**点一句现成的，或者自己输一句**")
    cols = st.columns(4)
    for i, (name, text) in enumerate(sentiment.SAMPLES):
        if cols[i % 4].button(name, key=f"ss{i}"):
            st.session_state["stext"] = text
    c2 = st.columns([1, 1, 2])
    if c2[0].button("随机一句", key="s_rand"):
        import random
        st.session_state["stext"] = random.choice(sentiment.EXTRA)

    text = st.text_area("待判文本", key="stext", height=90)

    if not text.strip():
        st.info("先输入一句话。")
        return

    res = sentiment.analyze(text)
    a, b = st.columns([1, 1])
    with a:
        st.plotly_chart(viz.gauge(res["score"], res["label"]), width="stretch")
    with b:
        m1, m2, m3 = st.columns(3)
        m1.metric("综合分", f"{res['score']:.3f}")
        m2.metric("判定", res["label"])
        m3.metric("引擎", res["engine"].split("（")[0])
        st.markdown(f"**词典法细分**：正面权重 {res['pos']}，负面权重 {res['neg']}，"
                    f"词典分 {res['lex_score']:.3f}")
        if res["hits"]:
            st.dataframe(
                [{"命中词": w, "贡献": v, "类型": k} for w, v, k in res["hits"]],
                width="stretch", hide_index=True)
        else:
            st.caption("词典里没有命中任何情感词，分数默认给 0.5。")

    st.caption("阈值：<0.4 负面，0.4~0.6 中性，>0.6 正面。")

    st.divider()
    st.markdown("#### 14 条人工标注评论：机器 vs 人工")
    df, summary = _comments()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("样本数", summary["total"])
    k2.metric("判对", summary["agree"])
    k3.metric("一致率", f"{summary['accuracy']:.1%}")
    k4.metric("引擎", summary["engine"].split("（")[0])

    left, right = st.columns([1.4, 1])
    with left:
        st.dataframe(df, width="stretch", hide_index=True, height=380)
    with right:
        dist = sentiment.distribution(df)
        st.plotly_chart(viz.donut(dist["情感"], dist["条数"], "机器判定分布"), width="stretch")

    st.markdown("#### 错在哪：否定的两种处理方式")
    neg = sentiment.negation_demo()
    st.dataframe(neg, width="stretch", hide_index=True)
    st.info("否定词会翻转情感，所以「不」不能放进停用词表——「不好」去掉「不」就变成「好」。"
            "这是词典法必须单独处理否定词的原因。")

    with st.expander("为什么只有 64%：五类典型错误"):
        for line in sentiment.misjudge_analysis():
            st.markdown(f"- {line}")

    with st.expander("L3~L5 进阶路线（可直接抄进作业报告的代码）"):
        for row in sentiment.advanced_roadmap():
            st.markdown(f"**{row['层级']}**（依赖 {row['依赖']}）")
            st.code(row["代码"], language="python")
            st.caption(row["说明"])
