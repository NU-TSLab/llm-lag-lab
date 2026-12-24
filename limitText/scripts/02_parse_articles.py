# 02_parse_articles.py
# 民法XML（e-Gov法令標準XML）の本則（MainProvision）だけを条単位に構造化する。
#   出力1: data/processed/articles.jsonl  … 1行1条（階層・見出し・項・号・本文）
#   出力2: data/processed/chunks.jsonl    … RAG用チャンク（原則1条1チャンク、長い条は項単位で分割）
# 附則（SupplProvision）は対象外。

import json
import os
import re

from lxml import etree

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML_PATH = os.path.join(BASE_DIR, "data", "raw", "minpo_129AC0000000089.xml")
OUT_DIR = os.path.join(BASE_DIR, "data", "processed")

LAW_NAME = "民法"
CHUNK_MAX_CHARS = 500  # これを超える条は項単位で分割する
HIER_TAGS = ["Part", "Chapter", "Section", "Subsection", "Division"]


def text_of(el):
    """ルビの読み（Rt）を除いて要素内のテキストを連結する。"""
    if el is None:
        return ""
    parts = []

    def walk(e):
        if e.tag == "Rt":
            if e.tail:
                parts.append(e.tail)
            return
        if e.text:
            parts.append(e.text)
        for c in e:
            walk(c)
        if e is not el and e.tail:
            parts.append(e.tail)

    walk(el)
    return re.sub(r"\s+", "", "".join(parts))


def sentences_text(el):
    """ParagraphSentence / ItemSentence 等の Sentence・Column を連結する。"""
    if el is None:
        return ""
    cols = el.findall("Column")
    if cols:
        return "\u3000".join(text_of(c) for c in cols)
    return "".join(text_of(s) for s in el.findall("Sentence"))


def parse_subitems(item_el):
    subs = []
    for s in item_el.findall("Subitem1"):
        subs.append({
            "title": text_of(s.find("Subitem1Title")),
            "text": sentences_text(s.find("Subitem1Sentence")),
        })
    return subs


def hierarchy_of(article):
    h = {t: None for t in HIER_TAGS}
    for anc in article.iterancestors():
        if anc.tag in HIER_TAGS:
            h[anc.tag] = text_of(anc.find(f"{anc.tag}Title"))
    return h


def paragraph_to_text(p):
    lines = []
    num = text_of(p.find("ParagraphNum"))
    body = sentences_text(p.find("ParagraphSentence"))
    lines.append((num + "\u3000" if num else "") + body)
    for it in p.findall("Item"):
        lines.append(text_of(it.find("ItemTitle")) + "\u3000" + sentences_text(it.find("ItemSentence")))
        for s in parse_subitems(it):
            lines.append(s["title"] + "\u3000" + s["text"])
    return "\n".join(lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tree = etree.parse(XML_PATH)
    main_prov = tree.find(".//MainProvision")

    articles = []
    last_caption = None
    for order, a in enumerate(main_prov.iter("Article"), start=1):
        caption = text_of(a.find("ArticleCaption")) or None
        if caption:
            last_caption = caption
        h = hierarchy_of(a)
        paragraphs = []
        for p in a.findall("Paragraph"):
            items = []
            for it in p.findall("Item"):
                items.append({
                    "title": text_of(it.find("ItemTitle")),
                    "text": sentences_text(it.find("ItemSentence")),
                    "subitems": parse_subitems(it),
                })
            paragraphs.append({
                "num": p.get("Num"),
                "num_label": text_of(p.find("ParagraphNum")),
                "text": sentences_text(p.find("ParagraphSentence")),
                "items": items,
                "full_text": paragraph_to_text(p),
            })
        body = "\n".join(p["full_text"] for p in paragraphs)
        is_deleted = body.strip() == "削除"
        articles.append({
            "order": order,
            "article_num": a.get("Num"),
            "article_title": text_of(a.find("ArticleTitle")),
            "caption": caption,
            "caption_effective": caption or last_caption,
            "part": h["Part"],
            "chapter": h["Chapter"],
            "section": h["Section"],
            "subsection": h["Subsection"],
            "division": h["Division"],
            "is_deleted": is_deleted,
            "paragraphs": paragraphs,
            "text": body,
        })

    # --- チャンク作成（削除条は除外） ---
    chunks = []
    for art in articles:
        if art["is_deleted"]:
            continue
        cap = art["caption_effective"] or ""
        header = f"{LAW_NAME} {art['article_title']}{cap}"
        paras = art["paragraphs"]
        if len(art["text"]) <= CHUNK_MAX_CHARS or len(paras) == 1:
            groups = [paras]
        else:
            groups, cur, size = [], [], 0
            for p in paras:
                plen = len(p["full_text"])
                if cur and size + plen > CHUNK_MAX_CHARS:
                    groups.append(cur)
                    cur, size = [], 0
                cur.append(p)
                size += plen
            if cur:
                groups.append(cur)
        for gi, g in enumerate(groups, start=1):
            body = "\n".join(p["full_text"] for p in g)
            chunks.append({
                "article_num": art["article_num"],
                "article_title": art["article_title"],
                "caption": cap or None,
                "paragraph_from": int(g[0]["num"]),
                "paragraph_to": int(g[-1]["num"]),
                "chunk_index": gi,
                "chunk_count": len(groups),
                "content": header + "\n" + body,
            })

    with open(os.path.join(OUT_DIR, "articles.jsonl"), "w", encoding="utf-8") as f:
        for a in articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT_DIR, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    n_del = sum(a["is_deleted"] for a in articles)
    n_split = sum(1 for c in chunks if c["chunk_index"] == 2)
    print(f"本則の条要素: {len(articles)}（うち削除: {n_del}、有効: {len(articles) - n_del}）")
    print(f"チャンク数: {len(chunks)}（項単位に分割した条: {n_split}）")
    print(f"本文総文字数（有効条）: {sum(len(a['text']) for a in articles if not a['is_deleted'])}")


if __name__ == "__main__":
    main()
