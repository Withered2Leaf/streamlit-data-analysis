# -*- coding: utf-8 -*-
"""页面②：数据清洗。"""
from __future__ import annotations

import streamlit as st

from app import state, viz
from app.core import table_ops


def render() -> None:
    st.subheader("② 数据清洗：顺序比技巧重要")
    orders, _, _ = state.base_tables()
    clean, report = state.cleaned()

    removed = len(orders) - len(clean)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("清洗前", f"{len(orders):,} 行")
    k2.metric("清洗后", f"{len(clean):,} 行", delta=f"-{removed}")
    k3.metric("金额最小值", f"{clean['amount'].min():,.2f}")
    k4.metric("金额中位数", f"{clean['amount'].median():,.2f}")

    st.caption("顺序：先结构（去重）→ 再内容（类型 / 文本 / 缺失 / 异常）→ 最后派生（月份 / 星期）。"
               "这个顺序不能反：如果先转数值，重复行会被算两次。")

    st.markdown("#### 九步清洗报告：每一步影响多少行、为什么这么做")
    st.dataframe(report, width="stretch", hide_index=True, height=420)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 清洗前后 dtype / 内存对比")
        st.dataframe(table_ops.dtype_compare(orders, clean),
                     width="stretch", hide_index=True)
        before = orders.memory_usage(deep=True).sum() / 1024
        after = clean.memory_usage(deep=True).sum() / 1024
        st.caption(f"整表内存 {before:,.0f} KB → {after:,.0f} KB"
                   f"（{(after - before) / before * 100:+.1f}%）")
    with c2:
        st.markdown("#### 缺失方案：不同字段不同策略")
        st.dataframe(table_ops.missing_table(orders),
                     width="stretch", hide_index=True, height=320)

    st.markdown("#### 清洗后的金额分布")
    st.plotly_chart(viz.hist(clean["amount"], "金额分布（离群值已按 P99.5 截断）", bins=50),
                    width="stretch")

    st.markdown("#### 状态与星期的实际构成")
    d1, d2 = st.columns(2)
    with d1:
        vc = clean["status"].value_counts().rename_axis("status").reset_index(name="订单数")
        st.plotly_chart(viz.bar(vc, "status", "订单数", "订单状态分布"), width="stretch")
    with d2:
        wd = clean["weekday"].value_counts().reindex(
            ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]).reset_index()
        wd.columns = ["星期", "订单数"]
        st.plotly_chart(viz.bar(wd, "星期", "订单数", "一周各天订单量"), width="stretch")

    with st.expander("清洗后的数据（前 30 行）"):
        st.dataframe(clean.head(30), width="stretch", height=340)
