# -*- coding: utf-8 -*-
"""文件数据处理智能体 · Streamlit 在线版。

运行：streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="文件数据处理智能体",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

from app import state
from app.views import (v_clean, v_home, v_join, v_perf, v_read, v_senti,
                       v_visual, v_word)

PAGES = {
    "🏠 项目总览": v_home.render,
    "① 读取数据": v_read.render,
    "② 数据清洗": v_clean.render,
    "③ 合并与透视": v_join.render,
    "④ 读取性能": v_perf.render,
    "⑤ 中文分词": v_word.render,
    "⑥ 情感分析": v_senti.render,
    "⑦ 数据可视化": v_visual.render,
}


def main() -> None:
    with st.sidebar:
        st.title("📊 数据处理智能体")
        st.caption("Python 数据分析 · Streamlit 在线版")
        page = st.radio("导航", list(PAGES.keys()), label_visibility="collapsed")
        st.divider()
        if st.button("🔄 重建示例数据", width="stretch"):
            state.reset_all()
            st.rerun()
        st.caption("示例数据由脚本按固定随机种子生成，每次重建结果一致。")
        st.caption("当前数据集：3000 行订单 + 320 行用户 + 48 行商品")

    PAGES[page]()


main()
