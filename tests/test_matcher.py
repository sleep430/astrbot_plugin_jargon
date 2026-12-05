"""matcher v2 单元测试：纯 Python，不依赖 AstrBot。

运行方式（仓库根目录）：
    python -m unittest tests.test_matcher -v
"""

import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matcher import match_jargons, normalize  # noqa: E402


def rec(content, meaning="含义", count=1):
    return {"content": content, "meaning": meaning, "count": count}


def hits(records, texts, limit=10):
    return [m["content"] for m in match_jargons(records, texts, limit=limit)]


class TestNormalize(unittest.TestCase):
    def test_case_and_space(self):
        self.assertEqual(normalize("  KSKBL   好  "), "kskbl 好")

    def test_fullwidth(self):
        self.assertEqual(normalize("ｋｓｋｂｌ"), "kskbl")

    def test_zero_width(self):
        self.assertEqual(normalize("a​b﻿c"), "abc")

    def test_none(self):
        self.assertEqual(normalize(None), "")


class TestOriginalBug(unittest.TestCase):
    def test_kskbl_no_false_recall(self):
        """原始 bug：kskbl 误召回 b（某身体器官）和 kb，且高频词排前面。"""
        records = [
            rec("kskbl", "哭死哭爆了", 5),
            rec("b", "某身体器官", 50),
            rec("kb", "恐怖", 30),
        ]
        self.assertEqual(hits(records, ["这操作真的 kskbl"]), ["kskbl"])

    def test_kskbl_upper_and_fullwidth(self):
        records = [rec("kskbl"), rec("b", count=99)]
        self.assertEqual(hits(records, ["KSKBL"]), ["kskbl"])
        self.assertEqual(hits(records, ["ｋｓｋｂｌ"]), ["kskbl"])


class TestIntraTokenRecall(unittest.TestCase):
    """连写场景：严格边界方案会漏，v2 词内切分必须能召回。"""

    def test_chinese_glued(self):
        self.assertEqual(hits([rec("hyw", "好无语")], ["你hyw"]), ["hyw"])

    def test_prefix_glued(self):
        self.assertEqual(hits([rec("hyw", "好无语")], ["nhyw"]), ["hyw"])

    def test_nsb(self):
        self.assertEqual(hits([rec("sb", "傻逼")], ["nsb"]), ["sb"])

    def test_suffix_glued(self):
        records = [rec("kskbl"), rec("b", count=99)]
        self.assertEqual(hits(records, ["kskbld"]), ["kskbl"])

    def test_intra_longest_first(self):
        """词内同时可切出长短词条时，最长优先。"""
        records = [rec("kskbl"), rec("kb"), rec("b", count=99)]
        # xkskblx 整体不是词条，内部应切出 kskbl 而非 kb
        self.assertEqual(hits(records, ["xkskblx"]), ["kskbl"])


class TestSingleLetterAndDigits(unittest.TestCase):
    def test_standalone_single_letter(self):
        self.assertEqual(hits([rec("b")], ["这个 b 好烦"]), ["b"])

    def test_single_letter_never_intra(self):
        for text in ("abc", "xbx", "nb", "kskbl"):
            self.assertEqual(hits([rec("b")], [text]), [], text)

    def test_digits_not_intra(self):
        self.assertEqual(hits([rec("114")], ["114514"]), [])

    def test_digits_exact(self):
        records = [rec("114514", "野兽先辈"), rec("114", "某数字")]
        self.assertEqual(hits(records, ["114514"]), ["114514"])
        self.assertEqual(hits([rec("114")], ["114"]), ["114"])


class TestChineseTerms(unittest.TestCase):
    def test_substring(self):
        self.assertEqual(hits([rec("社死", "社会性死亡")], ["大型社死现场"]), ["社死"])

    def test_longest_arbitration(self):
        records = [rec("想死", count=50), rec("好想死", count=1)]
        self.assertEqual(hits(records, ["我好想死"]), ["好想死"])

    def test_chinese_and_ascii_coexist(self):
        records = [rec("社死"), rec("hyw"), rec("b", count=99)]
        self.assertEqual(
            hits(records, ["大型社死现场"]), ["社死"]
        )
        got = hits(records, ["社死 hyw"])
        self.assertEqual(set(got), {"社死", "hyw"})


class TestRanking(unittest.TestCase):
    def test_current_message_first(self):
        """当前消息命中的词条优先于历史命中，即使后者更长、count 更高。"""
        records = [rec("好想死", count=100), rec("hyw", count=1)]
        texts = ["我好想死", "nhyw"]  # 末条为当前消息
        self.assertEqual(hits(records, texts), ["hyw", "好想死"])

    def test_longer_then_count(self):
        """同在当前消息时：更长优先；等长时 count 高优先。"""
        records = [rec("hyw", count=1), rec("sb", count=100)]
        got = hits(records, ["hyw sb"])
        self.assertEqual(got, ["hyw", "sb"])
        records2 = [rec("abc", count=1), rec("xyz", count=100)]
        self.assertEqual(hits(records2, ["abc xyz"]), ["xyz", "abc"])

    def test_limit(self):
        records = [rec("hyw"), rec("sb"), rec("kskbl")]
        got = hits(records, ["hyw sb kskbl"], limit=2)
        self.assertEqual(len(got), 2)


class TestRobustness(unittest.TestCase):
    def test_empty_and_malformed(self):
        self.assertEqual(hits([], ["anything"]), [])
        self.assertEqual(hits([rec("hyw")], []), [])
        self.assertEqual(hits([rec("hyw")], ["", None, "   "]), [])
        bad = [{"content": ""}, {"content": None}, {"no_content": 1}]
        self.assertEqual(hits(bad, ["hyw"]), [])
        # 缺 meaning / count 字段不炸
        got = match_jargons([{"content": "hyw"}], ["hyw"])
        self.assertEqual(got[0]["content"], "hyw")

    def test_duplicate_keys_dedup(self):
        records = [rec("KSKBL", count=1), rec("kskbl", count=2)]
        got = hits(records, ["kskbl"])
        self.assertEqual(len(got), 1)


class TestPerformance(unittest.TestCase):
    def test_perf_observation(self):
        """500 词条 × 20 文本粗测，只打印耗时不断言。"""
        records = [rec(f"w{i:03d}xy", count=i) for i in range(500)]
        records += [rec(f"黑话词条{i}") for i in range(100)]
        texts = [f"第{i}条消息 nhyw 随便聊聊 kskbl 哈哈哈" for i in range(20)]
        records += [rec("hyw"), rec("kskbl")]
        t0 = time.perf_counter()
        got = match_jargons(records, texts, limit=10)
        dt = (time.perf_counter() - t0) * 1000
        print(f"\n[perf] 600 词条 × 20 文本: {dt:.1f} ms, 命中 {len(got)} 条")
        self.assertLess(dt, 5000)  # 只防极端退化


if __name__ == "__main__":
    unittest.main(verbosity=2)
