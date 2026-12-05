"""使用侧：纯机械匹配（v2）。

匹配算法（详见 docs/matcher_optimization_plan.md）：
- 归一化：NFKC + 去零宽字符 + 小写化 + 折叠空白
- 纯字母数字词条走 token 切分：
  - 整词命中优先：token 本身是词条时直接命中，内部不再切分
  - 词内切分兜底：token 不是词条时枚举子串查词库，最长不重叠仲裁
    （解决 nhyw / nsb / kskbld 等连写场景的召回）
  - 单字母词条、纯数字词条仅允许整词命中（防 b / 114 式误召回）
- 中文/混合词条走全文子串匹配，首尾为字母数字时加动态边界
- 全局最长不重叠仲裁；分层排序：当前消息命中 > 词条更长 > count 更高
"""

import re
import unicodedata

_SPACE_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ASCII_TERM_RE = re.compile(r"^[a-z0-9]+$")
_DIGIT_TERM_RE = re.compile(r"^[0-9]+$")

# 词内切分的子串长度下限：单字母词条不允许在别的字母串内部命中
_MIN_INTRA_LEN = 2


def normalize(text: object) -> str:
    """NFKC 归一化 + 去零宽字符 + 小写化 + 折叠空白。"""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = _ZERO_WIDTH_RE.sub("", s)
    return _SPACE_RE.sub(" ", s.strip().lower())


def _build_terms(records: list[dict]) -> tuple[dict, list[dict]]:
    """预处理词条：归一化、按 key 去重、分型。

    Returns:
        (ascii_map, mixed_terms)
        ascii_map: 纯字母数字词条 {key: term}，用于 token 整词/词内切分
        mixed_terms: 中文/混合词条列表，pattern 已按首尾字符加好动态边界
    """
    ascii_map: dict[str, dict] = {}
    mixed: list[dict] = []
    seen: set[str] = set()
    for rec in records:
        key = normalize(rec.get("content"))
        if not key or key in seen:
            continue
        seen.add(key)
        try:
            count = int(rec.get("count", 0) or 0)
        except (TypeError, ValueError):
            count = 0
        term = {
            "key": key,
            "content": str(rec.get("content") or ""),
            "meaning": str(rec.get("meaning") or ""),
            "count": count,
            "pattern": None,
        }
        if _ASCII_TERM_RE.match(key):
            ascii_map[key] = term
        else:
            pattern = re.escape(key)
            if re.match(r"[a-z0-9]", key):
                pattern = r"(?<![a-z0-9])" + pattern
            if re.search(r"[a-z0-9]$", key):
                pattern = pattern + r"(?![a-z0-9])"
            term["pattern"] = re.compile(pattern)
            mixed.append(term)
    return ascii_map, mixed


def _select_non_overlap(hits: list[tuple]) -> list[tuple]:
    """最长不重叠仲裁：长度降序 -> count 降序 -> 起点升序，重叠即丢弃。"""
    ordered = sorted(
        hits,
        key=lambda h: (-(h[1] - h[0]), -h[2]["count"], h[0], h[2]["key"]),
    )
    accepted: list[tuple] = []
    for h in ordered:
        s, e = h[0], h[1]
        if any(s < ae and e > as_ for as_, ae, _, _ in accepted):
            continue
        accepted.append(h)
    return accepted


def _hits_in_text(
    text: str, ascii_map: dict, mixed: list[dict], max_term_len: int
) -> list[tuple]:
    """在一条归一化文本上收集命中并仲裁，返回 (start, end, term, path) 列表。"""
    hits: list[tuple] = []

    # A 路：纯字母数字词条，token 切分匹配
    for m in _ASCII_TOKEN_RE.finditer(text):
        token = m.group()
        base = m.start()
        term = ascii_map.get(token)
        if term is not None:
            # 整词命中优先：内部不再做任何子串切分
            hits.append((base, m.end(), term, "exact"))
            continue
        # 词内切分：枚举子串查词库，单字母/纯数字词条不参与
        L = len(token)
        if L < _MIN_INTRA_LEN or max_term_len < _MIN_INTRA_LEN:
            continue
        upper = min(L, max_term_len)
        for i in range(L):
            for j in range(i + _MIN_INTRA_LEN, min(i + upper, L) + 1):
                sub = token[i:j]
                t = ascii_map.get(sub)
                if t is None or _DIGIT_TERM_RE.match(sub):
                    continue
                hits.append((base + i, base + j, t, "intra"))

    # B 路：中文/混合词条，全文子串匹配（边界已编译进 pattern）
    for term in mixed:
        for m in term["pattern"].finditer(text):
            hits.append((m.start(), m.end(), term, "substr"))

    return _select_non_overlap(hits)


def match_jargons(
    records: list[dict], texts: list[str], limit: int = 10
) -> list[dict]:
    """在若干条文本中机械命中黑话，按匹配质量取前 limit 条。

    Args:
        records: store.get_matchable() 返回的词条列表
        texts: 待匹配文本（按时间顺序，越靠前越早，末条视为当前消息）
        limit: 最大返回条数
    """
    ascii_map, mixed = _build_terms(records)
    if not ascii_map and not mixed:
        return []
    max_term_len = max((len(k) for k in ascii_map), default=0)

    normalized_texts = [normalize(t) for t in texts]
    last = len(normalized_texts) - 1
    matches: dict[str, dict] = {}
    for index, text in enumerate(normalized_texts):
        if not text:
            continue
        is_current = index == last
        for _s, _e, term, path in _hits_in_text(
            text, ascii_map, mixed, max_term_len
        ):
            key = term["key"]
            rec = matches.get(key)
            if rec is None:
                matches[key] = {
                    "content": term["content"],
                    "meaning": term["meaning"],
                    "count": term["count"],
                    # 兼容旧字段；排序已改为分层排序，score 仅供参考
                    "score": float(term["count"]),
                    "first_index": index,
                    "length": len(key),
                    "is_current": is_current,
                    "path": path,
                }
            elif is_current:
                rec["is_current"] = True

    ordered = sorted(
        matches.values(),
        key=lambda m: (
            0 if m["is_current"] else 1,
            -m["length"],
            -m["count"],
            m["first_index"],
            m["content"],
        ),
    )
    return ordered[: max(1, int(limit))]


def format_injection(matches: list[dict]) -> str:
    """把命中结果格式化为注入 system prompt 的参考块。"""
    lines = [
        "以下黑话来自当前上下文中其他用户消息的机械匹配，仅作理解聊天语境的参考："
    ]
    for i, m in enumerate(matches, 1):
        lines.append(f"{i}. {m['content']}：{m['meaning']}")
    return "\n".join(lines)
