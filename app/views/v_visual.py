# -*- coding: utf-8 -*-
"""页面⑦：数据可视化。"""
from __future__ import annotations

import streamlit as st

from app import state, viz
from app.core import sentiment, table_ops


CHARTS = [
    "月度 GMV 趋势（折线）",
    "品类 GMV 排名（条形）",
    "城市 GMV 占比（环形）",
    "订单金额分布（直方图）",
    "品类金额分布（箱线图）",
    "单价与订单金额（散点）",
    "品类 × 月份（热力图）",
    "一周各天订单量（条形）",
    "用户消费 TOP20（条形）",
    "评论情感分布（环形）",
]

WHY = {
    CHARTS[0]: "时间序列看趋势和拐点：位置 > 长度，折线最直观。",
    CHARTS[1]: "比大小用条形，横向排布让长品类名不挤在一起。",
    CHARTS[2]: "看比例构成用环形；类别超过 5 个就不适合饼图了。",
    CHARTS[3]: "看偏态和离群值：直方图能一眼看出右偏的长尾。",
    CHARTS[4]: "箱线图直接暴露异常点，还能比较不同品类的离散程度。",
    CHARTS[5]: "两个连续变量的关系用散点，先看有没有明显相关再谈建模。",
    CHARTS[6]: "两个分类维度叠加连续值，热力图比一堆柱状图更省地方。",
    CHARTS[7]: "分类变量比较用条形，别用折线——折线暗示了连续性。",
    CHARTS[8]: "排名用横向条形，数值直接标在末端。",
    CHARTS[9]: "分布构成用环形，正/中/负三块一眼看清。",
}


def render() -> None:
    st.subheader("⑦ 数据可视化：先看数据长什么样，再决定画什么")
    st.caption("选图三步：① 数据是什么类型（时间 / 类别 / 连续）→ ② 要回答什么问题（趋势 / 比较 / 分布 / 关系）→ ③ 挑图形。")

    m, _ = state.merged()
    choice = st.selectbox("选一种图", CHARTS, index=0)
    st.info(WHY.get(choice, ""))

    if choice == CHARTS[0]:
        s = table_ops.dimension_summary(m)["month"]
        st.plotly_chart(viz.line(s, "month", "GMV", "月度 GMV 走势", "GMV"), width="stretch")

    elif choice == CHARTS[1]:
        s = table_ops.dimension_summary(m)["category"]
        st.plotly_chart(viz.bar(s, "category", "GMV", "品类 GMV 排名", horizontal=True),
                        width="stretch")

    elif choice == CHARTS[2]:
        s = m.groupby("city", observed=True)["amount"].sum().sort_values(ascending=False).reset_index()
        st.plotly_chart(viz.donut(s["city"], s["amount"], "城市 GMV 占比"), width="stretch")

    elif choice == CHARTS[3]:
        bins = st.slider("分箱数量", 10, 100, 45, step=5)
        st.plotly_chart(viz.hist(m["amount"], "订单金额分布", bins=bins), width="stretch")

    elif choice == CHARTS[4]:
        st.plotly_chart(viz.box(m, "category", "amount", "各品类订单金额分布"), width="stretch")

    elif choice == CHARTS[5]:
        st.plotly_chart(viz.scatter(m, "price", "amount", "商品单价 vs 订单金额",
                                    xlabel="商品单价（元）", ylabel="订单金额（元）"),
                        width="stretch")
        corr = m[["price", "amount"]].corr().iloc[0, 1]
        st.caption(f"皮尔逊相关系数 r = {corr:.3f}。相关系数只说明线性关系强弱，不代表因果。")

    elif choice == CHARTS[6]:
        pt = table_ops.pivot_demo(m).set_index("category").drop(index="合计", errors="ignore")
        pt = pt.drop(columns=[c for c in pt.columns if str(c) == "合计"], errors="ignore")
        st.plotly_chart(viz.heatmap(pt.reset_index(), "品类 × 月份 GMV 热力图"), width="stretch")

    elif choice == CHARTS[7]:
        wd = m["weekday"].value_counts().reindex(
            ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]).reset_index()
        wd.columns = ["星期", "订单数"]
        st.plotly_chart(viz.bar(wd, "星期", "订单数", "一周各天订单量"), width="stretch")

    elif choice == CHARTS[8]:
        s = table_ops.dimension_summary(m)["user"].head(20)
        st.plotly_chart(viz.bar(s, "user_id", "总金额", "用户消费 TOP20", horizontal=True),
                        width="stretch")

    elif choice == CHARTS[9]:
        df, _ = sentiment.analyze_comments()
        dist = sentiment.distribution(df)
        st.plotly_chart(viz.donut(dist["情感"], dist["条数"], "评论情感分布"), width="stretch")

    st.divider()
    with st.expander("十种图分别适合回答什么问题"):
        for k, v in WHY.items():
            st.markdown(f"- **{k}**：{v}")
