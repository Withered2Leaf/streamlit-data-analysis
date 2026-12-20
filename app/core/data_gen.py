# -*- coding: utf-8 -*-
"""示例数据生成器。

按课件里的电商订单场景，生成三张表（订单 / 用户 / 商品）、一份大文件、
一份 GBK 编码副本，以及中文文本分析用的文章、标题、评论、停用词。
数据里故意埋了课件提到的“脏数据”：重复主键、金额带符号、日期格式混乱、
状态带空格、极端大额订单……用来支撑清洗与关联实验。
"""
from __future__ import annotations

import datetime
import os
import random

import numpy as np
import pandas as pd

from ..config import DATA_DIR, FILES, data_path

CITIES = ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "南京"]
CATEGORIES = {
    "家电": (899, 6999),
    "服饰": (79, 899),
    "食品": (19, 299),
    "数码": (399, 8999),
    "美妆": (59, 1299),
    "图书": (29, 159),
}
STATUS = ["已完成", "已完成", "已完成", "已取消", "退款中", "待发货"]


# ------------------------------------------------------------------ 工具
def _amount_str(x: float) -> str:
    """把金额写成 CSV 里的“脏”字符串。"""
    return "￥%s" % format(x, ",.2f")


# ------------------------------------------------------------------ 用户表
def build_users(rng: random.Random) -> pd.DataFrame:
    rows = []
    for i in range(320):
        uid = "U%04d" % (2001 + i)
        city = rng.choice(CITIES)
        # 一部分城市写成“北京市”“ 上海 ”，用来演示 .str.strip / replace
        if i % 17 == 0:
            city = city + "市"
        elif i % 13 == 0:
            city = "  " + city + " "
        y = rng.choice([2024, 2025, 2026])
        m = rng.randint(1, 12)
        d = rng.randint(1, 28)
        reg = "%04d-%02d-%02d" % (y, m, d)
        # 15 个用户城市缺失
        if i in (7, 23, 41, 66, 88, 101, 133, 155, 177, 199, 211, 233, 255, 277, 299):
            city = ""
        rows.append({"user_id": uid, "city": city, "reg_date": reg})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 商品表
def build_products(rng: random.Random) -> pd.DataFrame:
    rows = []
    for i in range(48):
        pid = "P%03d" % (i + 1)
        cat = list(CATEGORIES)[i % len(CATEGORIES)]
        lo, hi = CATEGORIES[cat]
        price = round(rng.uniform(lo, hi), 2)
        rows.append({"product_id": pid, "category": cat, "price": price})
    df = pd.DataFrame(rows)
    # 故意让 P017 出现两次（不同单价）——课件“多对多关联导致 GMV 翻倍”的现场
    dup = df[df["product_id"] == "P017"].copy()
    dup["price"] = round(float(dup["price"].iloc[0]) * 1.15, 2)
    df = pd.concat([df, dup], ignore_index=True)
    return df


# ------------------------------------------------------------------ 订单表
def build_orders(rng: random.Random, users: pd.DataFrame,
                 products: pd.DataFrame) -> pd.DataFrame:
    price_map = (products.drop_duplicates("product_id")
                 .set_index("product_id")["price"].to_dict())
    pids = list(price_map)
    uids = users["user_id"].tolist()

    rows = []
    for i in range(3000):
        oid = "A%06d" % (100001 + i)
        uid = rng.choice(uids)
        pid = rng.choice(pids)
        qty = rng.choices([1, 2, 3], weights=[78, 17, 5])[0]
        amount = round(price_map[pid] * qty * rng.uniform(0.92, 1.05), 2)
        d = pd.Timestamp("2026-01-01") + pd.Timedelta(days=rng.randint(0, 179))
        dt = d.strftime("%Y-%m-%d")
        status = rng.choice(STATUS)
        rows.append({"order_id": oid, "user_id": uid, "product_id": pid,
                     "amount": amount, "dt": dt, "status": status})

    df = pd.DataFrame(rows)

    # 1) 完全重复行：45 条
    dup_idx = rng.sample(range(len(df)), 45)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    # 2) 主键重复但字段不同：18 条（改日期），需要人判
    key_dup = rng.sample(range(len(df)), 18)
    extra = df.iloc[key_dup].copy()
    extra["dt"] = (pd.to_datetime(extra["dt"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    df = pd.concat([df, extra], ignore_index=True)

    df = df.sample(frac=1, random_state=7).reset_index(drop=True)

    # 3) 金额列混入脏值
    # 先转 object：pandas 3.x 不允许把字符串写进 float 列（LossySetitemError）
    df["amount"] = df["amount"].astype(object)
    df["dt"] = df["dt"].astype(object)
    df["status"] = df["status"].astype(object)
    n = len(df)
    # 每一类脏值作用在不同的行上，避免同一格被改两次（比如先把金额改成 "N/A" 再取负数）
    pick = rng.sample(range(n), 40 + 22 + 20 + 12 + 16 + 8)
    p40, p22, p20, p12, p16, p8 = (pick[0:40], pick[40:62], pick[62:82],
                                   pick[82:94], pick[94:110], pick[110:118])
    for idx in p40:
        df.loc[idx, "amount"] = _amount_str(float(df.loc[idx, "amount"]))
    for idx in p22:
        df.loc[idx, "amount"] = "N/A"
    for idx in p20:
        df.loc[idx, "amount"] = "  %s  " % df.loc[idx, "amount"]
    for idx in p12:
        df.loc[idx, "amount"] = -abs(float(df.loc[idx, "amount"]))
    for idx in p16:
        df.loc[idx, "amount"] = ""
    for idx in p8:
        df.loc[idx, "amount"] = 12800.00

    # 4) 日期格式混乱
    for idx in rng.sample(range(n), 30):
        d = pd.Timestamp(df.loc[idx, "dt"])
        df.loc[idx, "dt"] = d.strftime("%Y/%m/%d")
    for idx in rng.sample(range(n), 15):
        d = pd.Timestamp(df.loc[idx, "dt"])
        df.loc[idx, "dt"] = "%d年%d月%d日" % (d.year, d.month, d.day)

    # 5) 状态带空格 / 简写
    for idx in rng.sample(range(n), 25):
        df.loc[idx, "status"] = str(df.loc[idx, "status"]) + " "
    for idx in rng.sample(range(n), 12):
        df.loc[idx, "status"] = "完成"

    return df


# ------------------------------------------------------------------ 大文件
def build_big(rng: random.Random, n: int = 200_000) -> pd.DataFrame:
    rs = np.random.default_rng(2026)
    pids = ["P%03d" % (i + 1) for i in range(48)]
    df = pd.DataFrame({
        "order_id": ["B%07d" % i for i in range(n)],
        "user_id": ["U%04d" % (2001 + int(x)) for x in rs.integers(0, 320, n)],
        "product_id": [pids[int(x)] for x in rs.integers(0, 48, n)],
        "amount": np.round(rs.gamma(2.0, 180.0, n), 2),
        "dt": pd.to_datetime("2026-01-01") + pd.to_timedelta(rs.integers(0, 180, n), unit="D"),
        "status": [STATUS[int(x)] for x in rs.integers(0, len(STATUS), n)],
        "city": [CITIES[int(x)] for x in rs.integers(0, len(CITIES), n)],
    })
    df["dt"] = df["dt"].dt.strftime("%Y-%m-%d")
    return df


# ------------------------------------------------------------------ 文本素材
NEWS_ARTICLE = """人工智能正在改变我们处理数据的方式。

过去，分析师需要手工打开表格，一行一行核对订单，既费时又容易出错。如今，借助 Python数据分析 工具链，读取、清洗、统计可以写成一条可复现的流水线。pandas 负责表格处理，matplotlib 负责数据可视化，jieba 与 自然语言处理 技术负责理解中文文本。

自然语言处理 是人工智能的重要分支。它要让计算机读懂人类的语言，第一步就是中文分词。与英文不同，中文句子没有空格，词语边界并不明显，所以需要 机器学习 模型来判断。jieba 提供了精确模式与全模式，还可以加载自定义词典，把“自然语言处理”“深度学习”“大语言模型”这样的专业术语作为整体切分出来。

分词之后是清洗与过滤。原始文本里夹杂着标点、换行和特殊符号，如果不清洗，词频统计会出现大量伪高频词。停用词表同样重要，“的、了、在、是”这些词出现得最多，却几乎不携带信息。把它们去掉，再按词性只保留名词，关键词榜单的质量会明显提升。

词频统计只是起点。TF-IDF 可以衡量一个词对某篇文档的代表性，共现分析可以发现词语之间的关联，LDA 主题模型则试图回答“这批文章到底在讨论什么”。情感分析更进一步，它给每一条评论打一个 0 到 1 的分数，把主观的文字变成可以统计的指标。

当然，简单的词典方法并不完美。模型只认词，不懂语境：“这个手机太贵了”里的“贵”是负面，但“太……了”这个句式又常被当成强烈情绪。反语、省略和领域黑话，都会让机器判断失误。真正可靠的做法，是先用小样本测出基线，再按需升级到 深度学习 模型或 大语言模型。

数据可视化 负责最后一步表达。折线图看趋势，柱形图比大小，饼图讲构成，热图找模式，箱线图识别异常。选图之前先问三个问题：数据是什么特征，要回答什么问题，哪种视觉编码最准确。工具会变，判断力不会。

从表格到文本，从统计到语义，Python数据分析 的完整链路是：读取、清洗、分析、可视化、解释。每一步都要能重跑，每一个结论都要能被别人复算。这，才是数据工作的底线。
"""

NEWS_TITLES = [
    ("人工智能助力医疗影像诊断，准确率再创新高", "科技"),
    ("国产大模型发布新版本，推理成本下降一半", "科技"),
    ("新能源汽车销量连续三个月增长", "汽车"),
    ("春节档电影票房突破八十亿元", "娱乐"),
    ("央行下调存款准备金率，市场流动性改善", "财经"),
    ("高校开设人工智能通识课，编程成为必修", "教育"),
    ("暴雨预警升级，多地启动应急响应", "社会"),
    ("国产手机品牌发布折叠屏新品", "科技"),
    ("芯片代工产能紧张，交期延长至半年", "财经"),
    ("足球联赛收官，主队逆转夺冠", "体育"),
    ("社区食堂试点扩容，老年人就餐更便利", "社会"),
    ("跨境电商出口增长，小包裹闯出大市场", "财经"),
    ("开源社区的协作模式正在改变软件开发", "科技"),
    ("博物馆推出数字展览，文物可以线上细看", "文化"),
    ("台风路径调整，沿海渔船回港避风", "社会"),
    ("大学生创业团队用算法优化校园配送", "教育"),
    ("咖啡品牌下沉三四线城市，门店数翻倍", "财经"),
    ("纪录片热播带火小众旅行目的地", "文化"),
    ("职业联赛引入视频裁判，争议判罚减少", "体育"),
    ("智能家居设备接入统一协议，互联更简单", "科技"),
]

COMMENTS = [
    ("这部电影太好看了，剧情紧凑，演员演技在线", "正面"),
    ("质量很差，收到就是坏的，已经退货了", "负面"),
    ("一般般，没什么感觉，谈不上好也谈不上坏", "中性"),
    ("这个手机太贵了，性价比不高", "负面"),
    ("物流很快，包装完好，下次还来", "正面"),
    ("客服态度不错，问题解决得挺快", "正面"),
    ("屏幕有划痕，客服还不给换，太失望了", "负面"),
    ("东西还可以，就是发货有点慢", "中性"),
    ("真是太好了呢，等了半个月才到（白眼）", "负面"),
    ("价格便宜，质量也还行，日常用够了", "正面"),
    ("不建议购买，用了两天就坏了", "负面"),
    ("包装很精致，送人很合适", "正面"),
    ("颜色和图片有点色差，其他都好", "中性"),
    ("性价比超高，比实体店便宜不少", "正面"),
]


STOPWORDS = """的 了 在 是 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好 自己 这
我们 他们 她 他 它 们 这个 那个 这些 那些 什么 怎么 为什么 因为 所以 但是 而且 如果 虽然 然后 还是
可以 已经 现在 今天 明天 昨天 时候 一些 一样 这样 那样 以及 与 及 或 而 被 把 让 给 对 从 向 于 之
并且 不过 只是 就是 还有 不是 不能 不会 可能 应该 需要 进行 通过 使用 时候 方面 问题 情况 方法 过程
非常 特别 比较 更加 最 太 挺 真的 其实 确实 当然 已经 一直 总是 经常 有时 大概 也许 差不多
数据 时候 东西 地方 事情 方式 结果 内容 部分 各种 每个 任何 所有 其他 另外 其中 基础上
""".split()

USERDICT = """自然语言处理 2000 n
机器学习 2000 n
深度学习 2000 n
大语言模型 2000 n
Python数据分析 1500 n
数据可视化 1500 n
情感分析 1500 n
词频统计 1200 n
主题模型 1200 n
人工智能 1500 n
停用词 1000 n
自定义词典 1000 n
"""


# ------------------------------------------------------------------ 入口

# =================================================================== 导入示例
SAMPLE_FILES = {
    "sales": "销售明细.csv",
    "sales_gbk": "销售明细_gbk.csv",
    "staff": "员工信息.xlsx",
}


def build_sample_files(force: bool = False) -> dict:
    """生成“导入数据文件”用的几个例子：销售明细 CSV（utf-8 / gbk）+ 员工信息 Excel。"""
    out = os.path.join(DATA_DIR, "samples")
    os.makedirs(out, exist_ok=True)
    paths = {k: os.path.join(out, v) for k, v in SAMPLE_FILES.items()}
    if not force and all(os.path.exists(p) for p in paths.values()):
        return paths

    rng = random.Random(7)
    n = 260
    regions = ["华东", "华北", "华南", "西南", "东北"]
    products = ["笔记本电脑", "无线鼠标", "机械键盘", "显示器", "耳机", "移动硬盘"]
    people = ["张三", "李四", "王五", "赵六"]
    start = datetime.date(2026, 1, 1)
    rows = []
    for i in range(n):
        d = start + datetime.timedelta(days=rng.randint(0, 179))
        qty = rng.randint(1, 12)
        price = round(rng.choice([59, 99, 129, 199, 399, 1299, 2999]) * rng.uniform(0.9, 1.1), 2)
        rows.append({
            "订单号": "S%05d" % (10000 + i),
            "日期": d.strftime("%Y-%m-%d"),
            "地区": rng.choice(regions),
            "产品": rng.choice(products),
            "数量": qty,
            "单价": price,
            "金额": round(qty * price, 2),
            "负责人": rng.choice(people),
        })
    df = pd.DataFrame(rows)
    for idx in rng.sample(range(n), 8):       # 留一点空值
        df.loc[idx, "金额"] = None
    df = pd.concat([df, df.sample(5, random_state=1)], ignore_index=True)
    df.to_csv(paths["sales"], index=False, encoding="utf-8-sig")
    df.to_csv(paths["sales_gbk"], index=False, encoding="gbk")

    staff = pd.DataFrame({
        "工号": ["E%03d" % i for i in range(1, 41)],
        "姓名": ["员工%02d" % i for i in range(1, 41)],
        "部门": [rng.choice(["运营", "研发", "市场", "财务", "客服"]) for _ in range(40)],
        "入职年份": [rng.randint(2018, 2026) for _ in range(40)],
        "月薪": [rng.randint(6, 26) * 1000 for _ in range(40)],
    })
    dept = pd.DataFrame({
        "部门": ["运营", "研发", "市场", "财务", "客服"],
        "负责人": ["张三", "李四", "王五", "赵六", "钱七"],
        "人数上限": [12, 15, 8, 5, 10],
    })
    with pd.ExcelWriter(paths["staff"]) as w:
        staff.to_excel(w, sheet_name="员工", index=False)
        dept.to_excel(w, sheet_name="部门", index=False)
    return paths


def generate_all(force: bool = False, with_big: bool = True):
    """生成全部示例数据，返回 (文件路径字典, 说明列表)。"""
    logs = []
    paths = {k: data_path(v) for k, v in FILES.items()}
    need = force or not os.path.exists(paths["orders"])
    if need:
        rng = random.Random(2026)
        users = build_users(rng)
        products = build_products(rng)
        orders = build_orders(rng, users, products)

        users.to_csv(paths["users"], index=False, encoding="utf-8-sig")
        products.to_csv(paths["products"], index=False, encoding="utf-8-sig")
        orders.to_csv(paths["orders"], index=False, encoding="utf-8-sig")
        orders.to_csv(paths["orders_gbk"], index=False, encoding="gbk")
        logs.append("订单表 %d 行、用户表 %d 行、商品表 %d 行" %
                    (len(orders), len(users), len(products)))
        logs.append("已生成 UTF-8 与 GBK 两份订单 CSV（用于编码实验）")

        with open(paths["stopwords"], "w", encoding="utf-8") as f:
            f.write("\n".join(STOPWORDS))
        with open(paths["userdict"], "w", encoding="utf-8") as f:
            f.write(USERDICT)
        with open(paths["news"], "w", encoding="utf-8") as f:
            f.write(NEWS_ARTICLE)
        pd.DataFrame(NEWS_TITLES, columns=["title", "category"]).to_csv(
            paths["titles"], index=False, encoding="utf-8-sig")
        pd.DataFrame(COMMENTS, columns=["comment", "human_label"]).to_csv(
            paths["comments"], index=False, encoding="utf-8-sig")
        logs.append("已生成中文文章、20 条新闻标题、14 条带人工标注的评论")

    if with_big and (force or not os.path.exists(paths["big"])):
        big = build_big(random.Random(2026))
        big.to_csv(paths["big"], index=False, encoding="utf-8-sig")
        logs.append("大文件 orders_big.csv 已生成：%d 行，%.1f MB" %
                    (len(big), os.path.getsize(paths["big"]) / 1024 / 1024))

    build_sample_files(force=force)

    return paths, logs
