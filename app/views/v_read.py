# -*- coding: utf-8 -*-
"""页面①：读取数据。"""
from __future__ import annotations

import streamlit as st

from app import state
from app.core import table_ops


def render() -> None:
    st.subheader("① 读取数据：先解决「读得进来、看得明白」")
    orders, users, products = state.base_tables()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("订单表", f"{len(orders):,} 行")
    k2.metric("字段数", len(orders.columns))
    k3.metric("用户表 / 商品表", f"{len(users)} / {len(products)}")
    k4.metric("金额列 dtype", str(orders["amount"].dtype), help="还是 object，因为混了「￥1,299.00」和「N/A」")

    st.markdown("#### 1 · 编码：这份 CSV 为什么必须用 GBK 读")

    enc = table_ops.encoding_demo()
    a, b = st.columns(2)
    with a:
        if enc.get("utf8_ok"):
            st.success("utf-8 解码成功")
        else:
            st.error("utf-8 解码失败")
            st.caption(str(enc.get("utf8_error", ""))[:180])
        st.code(enc.get("utf8_text", ""), language=None)
    with b:
        st.success("gbk 解码正常")
        st.code(enc.get("gbk_text", ""), language=None)

    st.caption("判断依据不是猜：utf-8 解不出来会直接抛 UnicodeDecodeError，报错位置就是那个字节；"
               "能解出正常中文的编码才是对的。Windows 记事本存的 csv 一般就是 GBK。")

    st.markdown("#### 2 · 初查表：字段 / 类型 / 缺失 / 唯一值 / 内存")
    st.dataframe(table_ops.profile(orders), width="stretch", hide_index=True)

    with st.expander("初查五件套：shape / head / dtypes / info / describe"):
        st.code(table_ops.quick_report(orders), language=None)

    with st.expander("Series 索引对齐：两个索引不同的 Series 相加"):
        st.code(table_ops.sample_series_demo(), language=None)

    st.markdown("#### 3 · 筛选三件套：loc / iloc / query")
    demos = table_ops.filter_demos(orders)
    tabs = st.tabs([d["name"] for d in demos])
    for tab, d in zip(tabs, demos):
        with tab:
            st.code(d["code"], language="python")
            st.info(d["meaning"])
            st.caption(f"命中 {d['rows']:,} 行")
            st.dataframe(d["df"], width="stretch", height=260)

    st.markdown("#### 4 · 内存：全量副本 vs 只取几列 vs 类型优化")
    mem = table_ops.memory_compare(orders)
    rows = [{"方案": k, "行数": v[0], "内存(MB)": v[1]} for k, v in mem.items()]
    m1, m2 = st.columns([1, 1])
    with m1:
        st.dataframe(rows, width="stretch", hide_index=True)
    with m2:
        st.caption("order_id / user_id / product_id / status 转 category，amount 转 float32，"
                   "字符串列的内存能降一个数量级——这就是「只读需要的列 + 显式 dtype」的价值。")

    with st.expander("数据原貌（前 20 行）"):
        st.dataframe(orders.head(20), width="stretch", height=320)
