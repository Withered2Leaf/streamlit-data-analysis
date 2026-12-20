# -*- coding: utf-8 -*-
"""共享数据状态。

Streamlit 每次交互都会把脚本从头跑一遍，所以耗时的读取/清洗必须缓存：
- @st.cache_resource：跑一次就够、不适合序列化的东西（这里是“确保数据文件存在”）
- @st.cache_data：返回 DataFrame 的结果（订单表、清洗结果、关联结果）
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.config import FILES, data_path
from app.core import data_gen, table_ops


@st.cache_resource(show_spinner="首次启动，正在准备示例数据…")
def bootstrap() -> bool:
    """仓库里带了小数据集，这里只补齐缺失的文件（不含 20 万行大文件）。"""
    data_gen.generate_all(force=False, with_big=False)
    return True


@st.cache_data(show_spinner=False)
def base_tables():
    """原始订单表（金额仍是文本，保留脏数据）+ 用户表 + 商品表。"""
    bootstrap()
    orders = table_ops.load_orders()          # utf-8 读，ing 金额为文本
    users = pd.read_csv(data_path(FILES["users"]), encoding="utf-8-sig")
    products = pd.read_csv(data_path(FILES["products"]), encoding="utf-8-sig")
    return orders, users, products


@st.cache_data(show_spinner=False)
def cleaned():
    """清洗后的订单表 + 九步报告。"""
    orders, _, _ = base_tables()
    clean, report = table_ops.clean_pipeline(orders)
    return clean, report


@st.cache_data(show_spinner=False)
def merged(how: str = "left", dedup_products: bool = True):
    """订单 ⟕ 用户 ⟕ 商品。"""
    _, users, products = base_tables()
    clean, _ = cleaned()
    return table_ops.build_merged(clean, users, products, how, dedup_products)


@st.cache_data(show_spinner=False)
def big_file():
    """20 万行大文件：仓库里不带（11MB），第一次用到时按固定种子生成。"""
    bootstrap()
    p = data_path(FILES["big"])
    import os
    if not os.path.exists(p):
        data_gen.generate_all(force=False, with_big=True)
    return p


def reset_all():
    for fn in (bootstrap, base_tables, cleaned, merged, big_file):
        try:
            fn.clear()
        except Exception:
            pass
