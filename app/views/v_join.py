# -*- coding: utf-8 -*-
"""页面③：合并与透视。"""
from __future__ import annotations

import streamlit as st

from app import state, viz
from app.core import table_ops


def render() -> None:
    st.subheader("③ 合并与透视：merge 之前先验键")
    orders, users, products = state.base_tables()

    st.markdown("#### 1 · 关联质量体检")
    st.dataframe(table_ops.join_quality(orders, users, products),
                 width="stretch", hide_index=True)
    st.warning("商品表里 P017 有两行 → 直接 merge 会让订单行数被「复制」，GMV 跟着虚高。"
               "所以 merge 前先查右表主键唯不唯一，重复的先去掉再合。")

    st.markdown("#### 2 · 自己换参数看 merge 结果")
    c1, c2 = st.columns([1, 2])
    with c1:
        how = st.radio("连接方式 how", ["left", "inner", "right", "outer"], horizontal=False)
        dedup = st.toggle("商品表先去重（keep='first'）", value=True)
    m, logs = state.merged(how, dedup)
    with c2:
        n1, n2, n3 = st.columns(3)
        n1.metric("合并后行数", f"{len(m):,}")
        n2.metric("GMV 合计", f"{m['amount'].sum():,.0f}")
        n3.metric("城市覆盖", f"{m['city'].nunique()} 个")
        for line in logs:
            st.markdown(f"- {line}")
        if not dedup:
            st.error("没去重：行数膨胀，GMV 被重复计算。这就是「先体检再合并」的意义。")

    st.markdown("#### 3 · 三个维度各出一张汇总")
    summary = table_ops.dimension_summary(m)
    t1, t2, t3, t4 = st.tabs(["按用户", "按品类", "按月份", "透视 + transform"])
    with t1:
        st.dataframe(summary["user"].head(20), width="stretch", hide_index=True, height=340)
        st.caption("客单价 = 总金额 / 订单数，用来区分「大客户」和「高频小单客户」。")
    with t2:
        a, b = st.columns([1, 1])
        with a:
            st.dataframe(summary["category"], width="stretch", hide_index=True)
        with b:
            st.plotly_chart(viz.bar(summary["category"], "category", "GMV", "各品类 GMV", horizontal=True),
                            width="stretch")
    with t3:
        st.plotly_chart(viz.line(summary["month"], "month", "GMV", "月度 GMV 走势", "GMV"),
                        width="stretch")
        st.dataframe(summary["month"], width="stretch", hide_index=True)
    with t4:
        pt = table_ops.pivot_demo(m)
        st.markdown("**透视表：品类 × 月份（margins 带行列合计）**")
        st.dataframe(pt, width="stretch", hide_index=True)
        pt2 = pt.set_index("category").drop(index="合计", errors="ignore")
        pt2 = pt2.drop(columns=[c for c in pt2.columns if str(c) == "合计"], errors="ignore")
        st.plotly_chart(viz.heatmap(pt2.reset_index(), "品类 × 月份 GMV 热力图"),
                        width="stretch")
        st.markdown("**transform：每单金额占本城市均值的比例（行数不变）**")
        st.dataframe(table_ops.transform_demo(m).head(20),
                     width="stretch", hide_index=True, height=300)
        st.caption("transform 返回与原表同长度的结果，适合做「组内占比」这类派生列；"
                   "groupby + agg 只会返回一行一组。")
