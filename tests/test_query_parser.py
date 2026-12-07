"""查询条件解析器的日历换算、格式边界与离线兜底单元测试。"""

import unittest
from datetime import date
from unittest.mock import patch

import httpx

from steward.query_parser import (
    extract_explicit_doc_kinds,
    parse_search_query,
    resolve_time_expression,
)


class QueryParserUnitTest(unittest.TestCase):
    def test_resolve_absolute_and_relative_time_expressions(self):
        ref = date(2026, 11, 4)
        self.assertEqual(resolve_time_expression("2025年1月的餐饮发票", ref)[:2], ("2025-01-01", "2025-01-31"))
        self.assertEqual(resolve_time_expression("2024年12月6日的发票", ref)[:2], ("2024-12-06", "2024-12-06"))
        self.assertEqual(resolve_time_expression("2025年二季度的餐饮发票", ref)[:2], ("2025-04-01", "2025-06-30"))
        self.assertEqual(resolve_time_expression("去年第四季度的发票", ref)[:2], ("2025-10-01", "2025-12-31"))
        self.assertEqual(resolve_time_expression("2025 年下半年的餐饮发票", ref)[:2], ("2025-07-01", "2025-12-31"))
        self.assertEqual(resolve_time_expression("上个月的发票", ref)[:2], ("2026-10-01", "2026-10-31"))
        self.assertEqual(resolve_time_expression("去年夏天准备的日本签证材料", ref)[:2], ("2025-06-01", "2025-08-31"))
        self.assertEqual(resolve_time_expression("2048 小游戏源码", ref)[:2], (None, None))

    def test_format_distinguishes_file_kind_vs_topic_modifier(self):
        # 明确找某种文件格式
        self.assertEqual(extract_explicit_doc_kinds("报销用的 Excel 表格")[0], ["excel"])
        self.assertEqual(extract_explicit_doc_kinds("日本签证要填的 Word 文档")[0], ["word"])
        self.assertEqual(extract_explicit_doc_kinds("Architecting AI Agents 那份 pdf")[0], ["pdf"])
        # 格式词只是讨论话题，或只是通用内容体裁（申请表/笔记），不应触发硬过滤
        self.assertEqual(extract_explicit_doc_kinds("用 AI 做 PPT 的工作流")[0], [])
        self.assertEqual(extract_explicit_doc_kinds("手机网页怎么做屏幕适配")[0], [])
        self.assertEqual(extract_explicit_doc_kinds("研发部经费申请表")[0], [])
        self.assertEqual(extract_explicit_doc_kinds("llama.cpp 本地推理的笔记")[0], [])

    def test_offline_fallback_still_parses_explicit_conditions(self):
        with patch("openai.resources.chat.completions.Completions.create", side_effect=httpx.ConnectError("refused")):
            r1 = parse_search_query("2024 年 8 月整理的 PTE 资料", reference_date=date(2026, 11, 4))
            r2 = parse_search_query("报销相关文件夹里的团建资料", reference_date=date(2026, 11, 4))
            r3 = parse_search_query("React Native 长列表性能优化", reference_date=date(2026, 11, 4))

        self.assertEqual(r1.parser_status, "fallback_offline")
        self.assertEqual((r1.date_from, r1.date_to, r1.date_type), ("2024-08-01", "2024-08-31", "file"))
        self.assertEqual(r1.topic_query, "PTE 资料")

        self.assertEqual(r2.location, "报销相关")
        self.assertEqual(r2.topic_query, "团建资料")

        self.assertFalse(r3.has_filters)
        self.assertEqual(r3.topic_query, "React Native 长列表性能优化")

    def test_english_queries_support_time_format_and_folder(self):
        ref = date(2026, 11, 4)
        self.assertEqual(resolve_time_expression("invoices from January 2025", ref)[:2], ("2025-01-01", "2025-01-31"))
        self.assertEqual(resolve_time_expression("notes in the past 7 days", ref)[:2], ("2026-10-28", "2026-11-04"))
        self.assertEqual(extract_explicit_doc_kinds("budget spreadsheets")[0], ["spreadsheet"])
        self.assertEqual(extract_explicit_doc_kinds("how to optimize JSON parsing")[0], [])

        with patch("openai.resources.chat.completions.Completions.create", side_effect=httpx.ConnectError("refused")):
            en_res = parse_search_query("PDF files downloaded last month in Downloads folder", reference_date=ref)
            en_for = parse_search_query("Excel spreadsheets for 2026 budget application", reference_date=ref)
            pure_html = parse_search_query("个人技术文档输出文件夹里的 HTML 网页", reference_date=ref)
            pure_all_excel = parse_search_query("所有的 Excel 表格", reference_date=ref)
            neg_inv = parse_search_query("简历文件夹里的发票", reference_date=ref)
        self.assertEqual((en_res.date_from, en_res.date_to, en_res.date_type), ("2026-10-01", "2026-10-31", "file"))
        self.assertEqual(en_res.doc_kinds, ["pdf"])
        self.assertEqual(en_res.location, "Downloads")
        self.assertTrue(en_res.is_pure_filter)

        self.assertEqual((en_for.date_from, en_for.date_to), ("2026-01-01", "2026-12-31"))
        self.assertEqual(en_for.doc_kinds, ["excel"])
        self.assertFalse(en_for.is_pure_filter)

        self.assertTrue(pure_html.is_pure_filter)
        self.assertEqual(pure_html.location, "个人技术文档输出")
        self.assertEqual(pure_html.doc_kinds, ["html"])

        self.assertTrue(pure_all_excel.is_pure_filter)
        self.assertEqual(pure_all_excel.doc_kinds, ["excel"])

        # "发票"是具体业务单据体裁而非空泛容器词，绝不能标为纯列举，否则会把简历文件夹里的简历直接放行返回
        self.assertFalse(neg_inv.is_pure_filter)
        self.assertEqual(neg_inv.topic_query, "发票")


if __name__ == "__main__":
    unittest.main()
