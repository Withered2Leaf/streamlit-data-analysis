# -*- coding: utf-8 -*-
"""页面⑤：中文分词。"""
from __future__ import annotations

import streamlit as st

from app import viz
from app.core import texting


def render() -> None:
    st.subheader("⑤ 中文分词：读取 → 清洗 → 分词 → 去停用词 → 词频 → 画图")

    if "txt" not in st.session_state:
        st.session_state["txt"] = texting.SAMPLES[0][1]

    st.markdown("**点一个示例，或者自己输一段**")
    cols = st.columns(4)
    for i, (name, text) in enumerate(texting.SAMPLES[:8]):
        if cols[i % 4].button(name, key=f"ws{i}"):
            st.session_state["txt"] = text
    c2 = st.columns([1, 1, 2])
    if c2[0].button("随机一句", key="w_rand"):
        st.session_state["txt"] = texting.random_sentence()
    if c2[1].button("清空", key="w_clear"):
        st.session_state["txt"] = ""

    text = st.text_area("待分析文本", key="txt", height=170)

    if not text.strip():
        st.info("先在上面输入一段中文，或者点一个示例。")
        return

    d = texting.tokenize_detail(text)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("原始字符", f"{d['chars']:,}")
    k2.metric("清洗后字符", f"{d['clean_chars']:,}")
    k3.metric("分词结果", f"{d['seg_count']:,}")
    k4.metric("去停用词", f"-{d['stop_removed']}")
    k5.metric("最终有效词", f"{d['final_count']:,}")
    st.progress(min(1.0, d["clean_ratio"]), text=f"有效字符占比 {d['clean_ratio']:.1%}")

    t1, t2, t3, t4 = st.tabs(["六步中间结果", "词频 TOP15", "词性 / TF-IDF", "共现 / 主题"])
    with t1:
        st.markdown(f"**分词引擎**：`{d['engine']}`")
        st.markdown(f"**自定义词典**：{'已加载 data/userdict.txt' if texting.HAS_JIEBA else '未安装 jieba，使用内置滑窗分词'}")
        st.caption("清洗只保留汉字、字母、数字，标点和换行去掉——否则「的、，」会混进词频。")
        st.code(" / ".join(d["tokens"][:80]) if d["tokens"] else "（没有有效词）", language=None)
    with t2:
        pairs = texting.word_freq(d["tokens"], topn=15)
        a, b = st.columns([1, 1])
        with a:
            st.dataframe(texting.freq_table(d["tokens"], topn=15),
                         width="stretch", hide_index=True)
        with b:
            st.plotly_chart(viz.bar_pairs(pairs, "词频 TOP15"), width="stretch")
    with t3:
        pos = texting.pos_demo(text)
        nouns = [w for w, f in pos if str(f).startswith("n")]
        st.markdown(f"**词性标注**：共 {len(pos)} 个词，其中名词 {len(nouns)} 个（名词往往是关键词候选）")
        st.write("　".join(f"`{w}/{f}`" for w, f in pos[:60]))
        corpus = [texting.SAMPLES[0][1], texting.SAMPLES[1][1], texting.SAMPLES[2][1], text]
        tfidf = texting.tfidf(corpus, topn=8)
        st.markdown(f"**手写 TF-IDF**：{tfidf['docs']} 篇文档，词表 {tfidf['vocab']} 个词")
        st.caption("tf = 词频/文档长度，idf = ln((1+N)/(1+df))+1：同一篇里出现多、但在所有文档里不常见的词，得分最高。")
        st.dataframe(tfidf["rows"], width="stretch", hide_index=True)
    with t4:
        pairs = texting.cooccurrence(d["tokens"], window=5, topn=12)
        st.markdown("**共现分析**：窗口内共同出现的词对")
        if pairs:
            st.plotly_chart(viz.bar_pairs([(f"{a}—{b}", c) for a, b, c in pairs], "共现词对 TOP12"),
                            width="stretch")
        else:
            st.caption("文本太短，还没有共现词对。")
        topics = texting.topic_demo([texting.SAMPLES[i][1] for i in range(6)] + [text])
        st.markdown(f"**主题**：{topics['engine']}")
        st.dataframe(topics["topics"], width="stretch", hide_index=True)

    with st.expander("文件读写演示：w / r / a 三种模式"):
        fo = texting.file_ops_demo()
        st.code(fo["path"], language=None)
        st.markdown("**w 模式写入**")
        st.code(fo["write"], language=None)
        st.markdown("**r 模式一次读完**")
        st.code(fo["read_all"], language=None)
        st.markdown("**逐行读**")
        st.code(fo["read_lines"], language=None)
        st.caption(f"追加一行后共 {fo['append_lines']} 行。")
        for mode, desc in fo["modes"]:
            st.markdown(f"- `{mode}`：{desc}")
