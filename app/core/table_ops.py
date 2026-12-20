# -*- coding: utf-8 -*-
"""表格处理核心逻辑：读数、初查、筛选、清洗、关联、聚合、性能基准。

所有函数只做计算并返回结果（DataFrame / dict / 文本），
不弹窗、不打印，方便被 Tkinter 界面直接调用，也方便单独测试。
"""
from __future__ import annotations

import io
import os
import time
import warnings

import numpy as np
import pandas as pd

from ..config import FILES, REPORT_DIR, data_path

# 订单表里用来当“字符串”读的列（订单号、用户号、商品号都不是数字）
ID_DTYPE = {"order_id": "string", "user_id": "string", "product_id": "string"}


# =================================================================== 读取
def load_orders(path: str | None = None, encoding: str = "utf-8",
                usecols=None, dtype=None, parse_dates=None, nrows=None) -> pd.DataFrame:
    """按课件要求显式给出 sep / header / encoding。"""
    return pd.read_csv(
        path or data_path(FILES["orders"]),
        sep=",", header=0, encoding=encoding,
        usecols=usecols, dtype=dtype, parse_dates=parse_dates, nrows=nrows,
        na_values=["", "N/A", "NA", "null", "-"],
    )


def encoding_demo() -> dict:
    """同一份中文 CSV 用 utf-8 与 gbk 分别读，观察差异。"""
    gbk_path = data_path(FILES["orders_gbk"])
    out = {"path": gbk_path}
    try:
        with open(gbk_path, "rb") as f:
            raw = f.read()
        out["bytes"] = len(raw)
        out["utf8_ok"] = True
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            out["utf8_ok"] = False
            out["utf8_error"] = "UnicodeDecodeError: %s" % e
            text = raw.decode("utf-8", errors="replace")
        out["utf8_text"] = "\n".join(text.splitlines()[:6])
        out["gbk_text"] = "\n".join(raw.decode("gbk").splitlines()[:6])
    except Exception as e:  # 文件不存在等
        out["utf8_text"] = out["gbk_text"] = "读取失败：%s" % e
    return out


def sample_series_demo() -> str:
    """两个索引不同的 Series 相加：标签对齐，缺失位置产生 NaN。"""
    s1 = pd.Series([10, 20, 30, 40], index=["北京", "上海", "广州", "深圳"], name="上半年")
    s2 = pd.Series([1, 2, 3, 4], index=["上海", "深圳", "杭州", "成都"], name="下半年")
    total = s1 + s2
    return (
        "s1（上半年）\n%s\n\ns2（下半年）\n%s\n\ns1 + s2（按标签对齐，索引取并集）\n%s\n\n"
        "结论：只有北京、上海、广州、深圳、杭州、成都六个标签参与运算；\n"
        "上海 = 20+1，深圳 = 40+4；北京、广州只在一侧出现，另一侧视为缺失 → NaN；\n"
        "杭州、成都同理。默认 fill_value 不生效时不会把缺失当 0，这是 Series 对齐的关键。"
        % (s1.to_string(), s2.to_string(), total.to_string())
    )


# =================================================================== 初查
def profile(df: pd.DataFrame) -> pd.DataFrame:
    """字段 / 类型 / 非空 / 缺失 / 缺失率 / 唯一值 / 内存 —— 一张初查表。"""
    rows = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        miss = int(s.isna().sum())
        rows.append({
            "字段": col,
            "类型": str(s.dtype),
            "非空数": int(n - miss),
            "缺失数": miss,
            "缺失率": "%.1f%%" % (miss / n * 100) if n else "0%",
            "唯一值": int(s.nunique(dropna=True)),
            "内存(KB)": round(s.memory_usage(deep=True) / 1024, 1),
        })
    return pd.DataFrame(rows)


def quick_report(df: pd.DataFrame, name: str = "orders") -> str:
    """初查五件套：shape / head / dtypes / info / describe。"""
    buf = io.StringIO()
    buf.write("【1】shape\n")
    buf.write("行数 %d，列数 %d\n\n" % df.shape)
    buf.write("【2】head(5)\n")
    buf.write(df.head(5).to_string() + "\n\n")
    buf.write("【3】dtypes\n")
    buf.write(df.dtypes.to_string() + "\n\n")
    buf.write("【4】info()\n")
    info = io.StringIO()
    df.info(buf=info)
    buf.write(info.getvalue() + "\n")
    buf.write("【5】describe()\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        buf.write(df.describe(include="all").to_string() + "\n")
    return buf.getvalue()


# =================================================================== 筛选
def filter_demos(df: pd.DataFrame) -> list[dict]:
    """四类索引 / 筛选各演示一次，并说明业务含义。"""
    d = df.copy()
    if "month" not in d.columns:
        d["month"] = pd.to_datetime(d["dt"], errors="coerce").dt.to_period("M").astype(str)
    # 金额列在读进来时是文本（含“￥1,299.00”“N/A”），
    # 直接比较会 TypeError，所以先用 to_numeric 转一列数值再筛。
    d["amount"] = pd.to_numeric(
        d["amount"].astype(str).str.replace("￥", "", regex=False)
        .str.replace(",", "", regex=False).str.strip(), errors="coerce")
    out = []

    r1 = d.loc[d["status"].astype(str).str.strip() == "已完成",
               ["order_id", "user_id", "amount", "dt", "status"]]
    out.append({
        "name": "布尔索引：已完成订单",
        "code": 'df.loc[df["status"].str.strip() == "已完成", ["order_id", "amount", "dt"]]',
        "meaning": "运营只看成交订单，排除取消与退款，是 GMV 口径的基础；先 strip 否则“已完成 ”会被漏掉。",
        "rows": len(r1), "df": r1.head(100),
    })

    r2 = d.iloc[0:10, [0, 1, 3]]
    out.append({
        "name": "位置索引：前 10 行的前 3 列",
        "code": "df.iloc[0:10, [0, 1, 3]]",
        "meaning": "iloc 按行列位置取数，适合“先抽样肉眼看数据长什么样”，与标签无关。",
        "rows": len(r2), "df": r2,
    })

    r3 = d.query("amount >= 2000 and amount <= 6000")
    out.append({
        "name": "query：2000~6000 元的中额订单",
        "code": 'df.assign(amount=pd.to_numeric(df["amount"], errors="coerce")) \\\n'
                '  .query("amount >= 2000 and amount <= 6000")',
        "meaning": "用表达式描述筛选条件，可读性比多层布尔括号好，适合给业务同学看。",
        "rows": len(r3), "df": r3.head(100),
    })

    if "city" in d.columns:
        r4 = d.loc[(d["month"] == "2026-03") & (d["city"] == "北京"), :]
        out.append({
            "name": "多条件 loc：3 月北京订单",
            "code": 'df.loc[(df["month"]=="2026-03") & (df["city"]=="北京")]',
            "meaning": "时间 + 地域双维筛选，常用于区域复盘。注意 & 两侧必须加括号。",
            "rows": len(r4), "df": r4.head(100),
        })
    return out


def memory_compare(df: pd.DataFrame) -> dict:
    """全量复制 vs 只取需要的列 vs 降 dtype 后的内存。"""
    full = df.copy()
    part = df[["order_id", "amount", "dt"]].copy()

    slim = df[["order_id", "user_id", "product_id", "amount", "dt", "status"]].copy()
    for c in ("order_id", "user_id", "product_id", "status"):
        slim[c] = slim[c].astype("category")
    slim["amount"] = pd.to_numeric(slim["amount"], errors="coerce").astype("float32")
    slim["dt"] = pd.to_datetime(slim["dt"], errors="coerce", format="mixed")

    def mb(x):
        return round(x.memory_usage(deep=True).sum() / 1024 ** 2, 3)

    return {
        "全量副本": (len(full), mb(full)),
        "只取 3 列": (len(part), mb(part)),
        "全列 + 类型优化": (len(slim), mb(slim)),
    }


VIEW_COPY_LOG = """【视图 vs 副本】
1) df[df["amount"] > 100]["amount"] = 0
   → 链式索引，赋值落在临时对象上，原表没变，pandas 抛 SettingWithCopyWarning。
2) sub = df[df["amount"] > 100].copy()
   sub["amount"] = 0            # 明确副本，安全
3) df.loc[df["amount"] > 100, "amount"] = 0
   → 用 loc 一次性定位行列，直接在原表改，不产生链式赋值。

【结论】要改原表用 loc；要独立分析先 .copy()。
pandas 3.x 默认 Copy-on-Write，链式赋值不再悄悄生效，但写代码的习惯仍应保持上面三条。"""


# =================================================================== 清洗
def is_order_table(df: pd.DataFrame) -> bool:
    """是不是示例里的订单表（有 order_id / amount / dt 三列）。"""
    return {"order_id", "amount", "dt"}.issubset(set(map(str, df.columns)))


def clean_pipeline(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """清洗流水线：结构 → 内容 → 派生，返回 (干净表, 清洗报告)。"""
    if not is_order_table(df):
        return clean_generic(df)
    d = df.copy()
    report = []

    def log(step, detail, rows, why):
        report.append({"步骤": step, "处理": detail, "影响行数": rows, "依据": why})

    n0 = len(d)
    # 1 结构：整行完全重复
    before = len(d)
    d = d.drop_duplicates()
    log("1 结构-整行去重", "drop_duplicates()", before - len(d),
        "一模一样的行就是重复录进去了，留一条就行，不然订单数和金额都算两遍。")

    # 2 结构：主键唯一
    before = len(d)
    d = d.sort_values("dt").drop_duplicates(subset=["order_id"], keep="last")
    log("2 结构-主键去重", "duplicated(subset=['order_id'], keep='last')",
        before - len(d),
        "一个订单号只能有一条记录，重复的留最新的那条，后写的一般是改过的。")

    # 3 内容：金额字符串规范化
    amount = d["amount"].astype("string").str.replace("￥", "", regex=False)
    amount = amount.str.replace(",", "", regex=False).str.strip()
    d["amount"] = pd.to_numeric(amount, errors="coerce")
    log("3 内容-金额转数值", "to_numeric(errors='coerce')", int(d["amount"].isna().sum()),
        "“￥1,299.00”这种是文本，没法求和，先把符号去掉再转成数字，转不了的先当空值。")

    # 4 内容：负值（方向错误）
    neg = int((d["amount"] < 0).sum())
    d.loc[d["amount"] < 0, "amount"] = d.loc[d["amount"] < 0, "amount"].abs()
    log("4 内容-负金额", "取绝对值", neg,
        "订单金额不该是负数，负数大多是退款冲正录进来的，这里统一取正。")

    # 5 内容：极端值
    q995 = d["amount"].quantile(0.995)
    out = int((d["amount"] > q995).sum())
    d["amount_outlier"] = d["amount"] > q995
    d["amount"] = d["amount"].clip(upper=round(q995, 2))
    log("5 内容-离群值", "P99.5 截断 + 打标记", out,
        "12800 这种比同类贵太多，可能是测试单或者批量采购，先截到 99.5% 的位置，另外打个标记留着。")

    # 6 内容：缺失
    miss = int(d["amount"].isna().sum())
    med = d["amount"].median()
    d["amount"] = d["amount"].fillna(med)
    log("6 内容-金额缺失", "中位数填充 %.2f" % med, miss,
        "空的不多（不到 3%），用中位数补上，整体分布不会被拉偏；要是空一大半就得删或者单独看了。")

    # 7 内容：日期统一
    d["dt"] = pd.to_datetime(d["dt"], errors="coerce", format="mixed")
    bad_dt = int(d["dt"].isna().sum())
    d = d.dropna(subset=["dt"])
    log("7 内容-日期解析", "to_datetime(format='mixed') → 删除无法解析", bad_dt,
        "日期有三种写法混着（2026-03-05、2026/3/5、2026年3月5日），先统一成日期类型，认不出来的行只能删。")

    # 8 内容：状态规范化
    before_status = d["status"].astype("string").str.strip()
    changed = before_status != d["status"].astype("string")
    d["status"] = before_status.replace({"完成": "已完成"})
    log("8 内容-状态清洗", "str.strip() + replace({'完成':'已完成'})", int(changed.sum()),
        "“已完成 ”后面多个空格、“完成”少个字，其实是同一个状态，不统一会被拆成好几组。")

    # 9 内容：ID 类型
    for c in ("order_id", "user_id", "product_id"):
        d[c] = d[c].astype("string").str.strip()

    # 10 派生
    d["month"] = d["dt"].dt.to_period("M").astype(str)
    d["weekday"] = d["dt"].dt.dayofweek.map(
        {0: "周一", 1: "周二", 2: "周三", 3: "周四", 4: "周五", 5: "周六", 6: "周日"})
    d["is_weekend"] = d["dt"].dt.dayofweek >= 5
    d["status"] = d["status"].astype("category")
    d["month"] = d["month"].astype("category")
    log("9 派生-时间维度", "month / weekday / is_weekend", len(d),
        "月份、星期这些放在最后算，日期没弄干净之前算出来都是错的。")

    d = d.reset_index(drop=True)
    log("合计", "原始 %d 行 → 干净 %d 行" % (n0, len(d)), n0 - len(d),
        "顺序就是先去重、再改内容、最后派生，每一步都能单独回头看、单独撤销。")
    return d, pd.DataFrame(report)


def clean_generic(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """导入的任意表格用这套通用规则：去重 → 去空格 → 数字列转换 → 缺失 → 日期派生。"""
    d = df.copy()
    report = []

    def log(step, detail, rows, why):
        report.append({"步骤": step, "处理": detail, "影响行数": rows, "依据": why})

    # 1 整行去重
    before = len(d)
    d = d.drop_duplicates()
    log("1 结构-整行去重", "drop_duplicates()", before - len(d),
        "一模一样的行一般是重复录入，留一条就行。")

    # 2 文本列去空格
    fixed = 0
    for c in d.columns:
        if d[c].dtype == object or str(d[c].dtype) in ("string", "str"):
            before_col = d[c].astype("string")
            after_col = before_col.str.strip()
            fixed += int((before_col != after_col).fillna(False).sum())
            d[c] = after_col
    log("2 内容-文本去空格", "str.strip()", fixed,
        "前后空格会让“北京”和“北京 ”变成两个值，分组的时候会莫名其妙多出一行。")

    # 3 看起来是数字的文本列转成数值
    conv = []
    for c in d.columns:
        if not (d[c].dtype == object or str(d[c].dtype) in ("string", "str")):
            continue
        raw = d[c].astype("string")
        trial = pd.to_numeric(
            raw.str.replace("￥", "", regex=False).str.replace(",", "", regex=False),
            errors="coerce")
        if trial.notna().sum() >= max(3, int(len(d) * 0.6)):
            d[c] = trial
            conv.append(str(c))
    log("3 内容-数字列转换", "to_numeric(errors='coerce')：" + ("、".join(conv) if conv else "无"),
        len(conv), "带￥或者千分位逗号的列是文本，不转成数字没法求和。")

    # 4 缺失值
    filled = 0
    for c in d.columns:
        n = int(d[c].isna().sum())
        if not n:
            continue
        filled += n
        if pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].fillna(d[c].median())
        else:
            d[c] = d[c].fillna("未知")
    log("4 内容-缺失值", "数值列填中位数，文本列填“未知”", filled,
        "空得不多就直接补上，数值补中位数、文字补“未知”，尽量别删行。")

    # 5 有日期列就拆出年月
    made = []
    for c in d.columns:
        name = str(c)
        if ("日期" in name or "时间" in name) and not pd.api.types.is_numeric_dtype(d[c]):
            try:
                d[c] = pd.to_datetime(d[c], format="mixed", errors="coerce")
                d[name + "_月"] = d[c].dt.month
                made.append(name)
            except Exception:
                pass
    log("5 派生-时间维度", "to_datetime + dt.month：" + ("、".join(made) if made else "无"),
        len(made), "有日期就把月份拆出来，后面按时间汇总不用再转一次。")

    return d, pd.DataFrame(report)


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """缺失方案表：比例、建议策略、理由。"""
    rules = {
        "order_id": ("删除", "主键，缺失即脏数据"),
        "user_id": ("删除或归入未知用户", "外键，缺失无法关联用户画像"),
        "product_id": ("删除", "外键，缺失无法归入品类"),
        "amount": ("中位数填充", "金额是核心指标，比例低时填充比删除更保样本"),
        "dt": ("删除", "时间缺失无法归月，也无法判断先后"),
        "status": ("填“未知”", "状态是分类，单独一类比丢掉整行更稳"),
        "city": ("填“未知”", "地域分析时“未知”可以单独成组"),
        "category": ("填“未分类”", "同上，避免整行被删"),
    }
    rows = []
    n = len(df)
    for col in df.columns:
        miss = int(df[col].isna().sum())
        if miss == 0:
            rows.append({"字段": col, "缺失数": 0, "缺失率": "0.0%",
                         "建议策略": "无需处理",
                         "理由": "本列无缺失；仍建议在入库时加非空校验"})
            continue
        strategy, why = rules.get(col, ("按比例判断", "缺失 <5% 可删，5%~30% 填充，>30% 考虑弃用该列"))
        rows.append({"字段": col, "缺失数": miss, "缺失率": "%.1f%%" % (miss / n * 100),
                     "建议策略": strategy, "理由": why})
    return pd.DataFrame(rows).sort_values("缺失数", ascending=False)


def dtype_compare(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """逐列对比清洗前后的 dtype 和内存，示例订单表按常用列顺序，别的表就按列顺序。"""
    rows = []
    if is_order_table(raw):
        cols = [c for c in ["order_id", "user_id", "status", "amount", "dt", "month"]
                if c in raw.columns and c in clean.columns]
    else:
        cols = [c for c in raw.columns if c in clean.columns]
    for c in cols:
        if True:
            rows.append({
                "字段": c,
                "清洗前": str(raw[c].dtype),
                "清洗后": str(clean[c].dtype),
                "前内存(KB)": round(raw[c].memory_usage(deep=True) / 1024, 1),
                "后内存(KB)": round(clean[c].memory_usage(deep=True) / 1024, 1),
            })
    return pd.DataFrame(rows)


# =================================================================== 关联
def join_quality(orders: pd.DataFrame, users: pd.DataFrame,
                 products: pd.DataFrame) -> pd.DataFrame:
    """关联质量报告：键是否唯一、重复明细、shape 变化。"""
    rows = []

    def one(name, key, left, right):
        lk = left[key].astype("string").str.strip()
        rk = right[key].astype("string").str.strip()
        dup = int(rk.duplicated().sum())
        rep = rk[rk.duplicated(keep=False)].unique().tolist()
        matched = float(lk.isin(set(rk.dropna())).mean() * 100)
        rows.append({
            "关联": name, "键": key,
            "左表行数": len(left), "右表行数": len(right),
            "右表重复键数": dup,
            "重复键示例": "、".join(rep[:5]) if rep else "—",
            "左表可匹配率": "%.1f%%" % matched,
            "结论": "右表键唯一，可安全 many-to-one" if dup == 0 else
                    "右表存在重复键，直接 merge 会让左表行数膨胀，必须先定口径",
        })

    one("订单 ← 用户", "user_id", orders, users)
    one("订单 ← 商品", "product_id", orders, products)

    # 现场演示多对多膨胀（金额列原始是文本，先转数值才能求和）
    demo = orders.merge(products, on="product_id", how="left")

    def _num(s):
        return pd.to_numeric(
            s.astype(str).str.replace("￥", "", regex=False)
            .str.replace(",", "", regex=False).str.strip(), errors="coerce")

    gmv_before = float(_num(orders["amount"]).sum())
    gmv_after = float(_num(demo["amount"]).sum())
    rows.append({
        "关联": "膨胀演示", "键": "product_id",
        "左表行数": len(orders), "右表行数": len(products),
        "右表重复键数": int(products["product_id"].duplicated().sum()),
        "重复键示例": "P017",
        "左表可匹配率": "100.0%",
        "结论": "merge 后 %d 行，GMV %.2f → %.2f（重复键让同一订单被计两次）"
                % (len(demo), gmv_before, gmv_after),
    })
    return pd.DataFrame(rows)


def build_merged(orders: pd.DataFrame, users: pd.DataFrame,
                 products: pd.DataFrame, how: str = "left",
                 dedup_products: bool = True):
    """订单为主表，左连接用户与商品；可选先去商品重复键。"""
    logs = []
    o = orders.copy()
    p = products.copy()
    if dedup_products:
        before = len(p)
        p = p.drop_duplicates(subset=["product_id"], keep="first")
        logs.append("商品表按 product_id 去重：%d → %d 行（保留首次出现的价格）" % (before, len(p)))

    u = users.copy()
    u["city"] = u["city"].astype("string").str.strip().str.replace("市", "", regex=False)
    u.loc[u["city"].isin(["", "nan"]) | u["city"].isna(), "city"] = "未知"

    m = o.merge(u, on="user_id", how=how)
    logs.append("订单 ← 用户（%s）：%d → %d 行" % (how, len(o), len(m)))
    m = m.merge(p, on="product_id", how=how, suffixes=("", "_商品"))
    logs.append("订单 ← 商品（%s）：→ %d 行；新增列 category / price" % (how, len(m)))
    return m, logs


def dimension_summary(m: pd.DataFrame) -> dict:
    """用户 / 品类 / 时间 三个维度各一张汇总。"""
    by_user = (m.groupby("user_id", observed=True)
               .agg(订单数=("order_id", "nunique"),
                    总金额=("amount", "sum"),
                    客单价=("amount", "mean"))
               .reset_index().sort_values("总金额", ascending=False))
    by_user["总金额"] = by_user["总金额"].round(2)
    by_user["客单价"] = by_user["客单价"].round(2)

    by_cat = (m.groupby("category", observed=True)
              .agg(订单数=("order_id", "nunique"),
                   销量=("amount", "size"),
                   GMV=("amount", "sum"))
              .reset_index().sort_values("GMV", ascending=False))
    by_cat["GMV"] = by_cat["GMV"].round(2)

    by_month = (m.groupby("month", observed=True)
                .agg(订单数=("order_id", "nunique"),
                     GMV=("amount", "sum"),
                     客单价=("amount", "mean"))
                .reset_index().sort_values("month"))
    by_month["GMV"] = by_month["GMV"].round(2)
    by_month["客单价"] = by_month["客单价"].round(2)
    return {"user": by_user, "category": by_cat, "month": by_month}


def pivot_demo(m: pd.DataFrame) -> pd.DataFrame:
    """品类 × 月份 的透视表，带行/列合计。"""
    pt = pd.pivot_table(m, index="category", columns="month", values="amount",
                        aggfunc="sum", margins=True, margins_name="合计",
                        fill_value=0, observed=True)
    pt = pt.round(2)
    pt.columns = [str(c) for c in pt.columns]
    return pt.reset_index()


def transform_demo(m: pd.DataFrame) -> pd.DataFrame:
    """每单金额占本城市平均金额的比例（transform 保持行数不变）。"""
    d = m.copy()
    d["city_avg"] = d.groupby("city", observed=True)["amount"].transform("mean").round(2)
    d["占城市均值比"] = (d["amount"] / d["city_avg"]).round(3)
    d["超均值"] = np.where(d["占城市均值比"] > 1, "是", "否")
    return d[["order_id", "city", "amount", "city_avg", "占城市均值比", "超均值"]]


def export_tables(result: dict, prefix: str = "汇总") -> str:
    """把三张汇总表落盘，返回目录。"""
    for k, df in result.items():
        df.to_csv(os.path.join(REPORT_DIR, "%s_%s.csv" % (prefix, k)),
                  index=False, encoding="utf-8-sig")
    return REPORT_DIR


# =================================================================== 性能
def _mb(df: pd.DataFrame) -> float:
    return round(df.memory_usage(deep=True).sum() / 1024 ** 2, 2)


def benchmark(nrows: int | None = None) -> pd.DataFrame:
    """同一份大文件，四种读法的耗时 / 峰值内存 / 结果一致性对照。"""
    path = data_path(FILES["big"])
    fallback = False
    if not os.path.exists(path):
        # 没生成大文件时用 3000 行订单表兜底，保证页面不空白
        path = data_path(FILES["orders"])
        fallback = True
    rows = []

    def add(name, us, mb, total, note):
        rows.append({"方案": name, "耗时(秒)": round(us / 1e6, 3),
                     "内存(MB)": mb, "金额合计": round(total, 2),
                     "说明": note + ("（当前用 orders.csv 兜底）" if fallback else "")})

    def _amt(frame):
        """金额列可能是文本（兜底用 orders.csv 时），统一转数值再求和。"""
        col = frame["amount"]
        if not pd.api.types.is_numeric_dtype(col):
            col = pd.to_numeric(
                col.astype(str).str.replace("￥", "", regex=False)
                .str.replace(",", "", regex=False).str.strip(), errors="coerce")
        return float(col.sum())

    def _num_col(series):
        if pd.api.types.is_numeric_dtype(series):
            return series.astype(float)
        return pd.to_numeric(
            series.astype(str).str.replace("￥", "", regex=False)
            .str.replace(",", "", regex=False).str.strip(), errors="coerce")

    # 1 全量默认
    t = time.perf_counter()
    d1 = pd.read_csv(path, encoding="utf-8-sig", nrows=nrows)
    dt1 = time.perf_counter() - t
    add("CSV 全量默认", dt1 * 1e6, _mb(d1), _amt(d1),
        "一次性读入，全部列按推断类型，最省事但最费内存")

    # 2 usecols + dtype
    t = time.perf_counter()
    d2 = pd.read_csv(path, encoding="utf-8-sig", nrows=nrows,
                     usecols=["amount", "status"],
                     dtype={"status": "category"})
    dt2 = time.perf_counter() - t
    add("CSV usecols + dtype", dt2 * 1e6, _mb(d2), _amt(d2),
        "只读需要的列，分类列转 category，内存显著下降")

    # 3 分块累加
    t = time.perf_counter()
    s = 0.0
    cnt = 0
    for chunk in pd.read_csv(path, encoding="utf-8-sig", usecols=["amount"],
                             chunksize=50000, nrows=nrows):
        s += float(_num_col(chunk["amount"]).sum())
        cnt += len(chunk)
    dt3 = time.perf_counter() - t
    add("分块读取(chunksize=5万)", dt3 * 1e6, 0.0, s,
        "内存恒定，适合超出内存的文件；不能对块均值再平均，要累加 sum 与 count")

    # 4 Parquet
    pq = os.path.join(REPORT_DIR, "orders_big.parquet")
    try:
        d1.to_parquet(pq, index=False)   # 每次重写，保证与 CSV 是同一份数据
        t = time.perf_counter()
        d4 = pd.read_parquet(pq)
        dt4 = time.perf_counter() - t
        add("Parquet 列式读取", dt4 * 1e6, _mb(d4), _amt(d4),
            "列式存储 + 自带 schema，读得快、体积小；需要 pyarrow")
    except Exception as e:
        rows.append({"方案": "Parquet 列式读取", "耗时(秒)": np.nan, "内存(MB)": np.nan,
                     "金额合计": np.nan, "说明": "当前环境不可用（%s）" % str(e)[:60]})

    return pd.DataFrame(rows)


def chunk_mean_demo(path: str | None = None) -> str:
    """分块求均值：正确做法 vs 错误做法（对块均值再平均）。"""
    path = path or data_path(FILES["big"])
    if not os.path.exists(path):
        path = data_path(FILES["orders"])
    total, cnt, means, sizes = 0.0, 0, [], []
    # 故意用不能整除的块大小，让“对块均值再平均”的错误暴露出来
    for chunk in pd.read_csv(path, encoding="utf-8-sig", usecols=["amount"],
                             chunksize=30000):
        col = chunk["amount"]
        if not pd.api.types.is_numeric_dtype(col):
            col = pd.to_numeric(
                col.astype(str).str.replace("￥", "", regex=False)
                .str.replace(",", "", regex=False).str.strip(), errors="coerce")
        total += float(col.sum())
        cnt += len(col)
        means.append(float(col.mean()))
        sizes.append(len(col))
    right = total / cnt
    wrong = float(np.mean(means))
    return ("分块累加：sum=%.2f，count=%d → 正确均值 %.4f\n"
            "对块均值直接平均 → 错误均值 %.4f（每块行数不同，会被小块拉偏）\n"
            "差值 %.4f" % (total, cnt, right, wrong, wrong - right))


def business_filters(m: pd.DataFrame) -> pd.DataFrame:
    """大数据下的四板斧：过滤前置的效果。"""
    rows = [
        {"手段": "1 usecols", "做法": "只读 amount/status/dt 三列", "收益": "IO 与内存同比下降"},
        {"手段": "2 过滤前置", "做法": "读入时先筛 status=='已完成' 再聚合", "收益": "中间结果变小，后续每一步都更快"},
        {"手段": "3 向量化", "做法": "用 df['a'] * df['b']，不用 for 循环 + append", "收益": "通常快 1~2 个数量级"},
        {"手段": "4 dtype", "做法": "status→category，amount→float32", "收益": "字符串列内存可降 90%"},
    ]
    return pd.DataFrame(rows)



