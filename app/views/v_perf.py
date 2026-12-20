# -*- coding: utf-8 -*-
"""页面④：读取性能。"""
from __future__ import annotations

import streamlit as st

from app import state, viz
from app.core import table_ops


@st.cache_data(show_spinner="正在跑四种读法，第一次大约需要 5~15 秒…")
def _bench():
    state.big_file()
    return table_ops.benchmark()


@st.cache_data(show_spinner="正在分块累加…")
def _chunk():
    state.big_file()
    return table_ops.chunk_mean_demo()


def render() -> None:
    st.subheader("④ 读取性能：同一份 20 万行，四种读法")
    st.caption("先问「数据多大」，再问「用什么工具」。仓库里不带 11MB 的大文件，"
               "第一次进来会按固定随机种子现场生成一份 20 万行的 orders_big.csv。")

    if st.button("重新生成并测试", type="primary"):
        _bench.clear()
        _chunk.clear()
        state.big_file.clear()
        st.rerun()

    with st.spinner("准备数据…"):
        bench = _bench()

    st.dataframe(bench, width="stretch", hide_index=True)
    st.plotly_chart(viz.perf_bars(bench), width="stretch")

    st.markdown("#### 分块求均值：为什么不能对每块均值再平均")
    st.code(_chunk(), language=None)
    st.info("每块行数不一样，直接对块均值求平均等于给每块相同权重，结果会被小块拉偏。"
            "正确做法是累加 sum 与 count，最后相除。")

    st.markdown("#### 大数据下的四板斧")
    st.dataframe(table_ops.business_filters(bench), width="stretch", hide_index=True)

    st.markdown("#### 结论")
    st.markdown(
        "- **全量默认读**：最省事，但内存最高；只读需要的列 + 指定 dtype，内存能降一个数量级。\n"
        "- **分块读**：内存恒定，适合文件比内存还大；代价是要自己累加。\n"
        "- **Parquet**：列式 + 自带 schema，读得快、体积小，但要先把 CSV 转一次。\n"
        "- 真实项目里通常就是「先 Parquet 化，再 usecols + dtype，实在太大再 chunksize」。")
