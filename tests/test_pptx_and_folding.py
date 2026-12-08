"""测试 .pptx 演示文稿提取以及搜索结果的正式文档优先排序与确定性折叠逻辑。"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pptx import Presentation
from pptx.util import Inches

from steward.extractors import extract_text
from steward.metadata import build_document_metadata
from steward.semantic_search import SearchResult, _prioritize_and_fold_results


class PptxExtractorTests(unittest.TestCase):
    def test_extract_pptx_slides_tables_and_speaker_notes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pptx_path = Path(tmpdir) / "AI_Agent架构评审.pptx"
            prs = Presentation()

            # 第 1 页：标题 + 副标题 + 演讲者备注
            slide1_layout = prs.slide_layouts[0]
            slide1 = prs.slides.add_slide(slide1_layout)
            slide1.shapes.title.text = "Steward 端侧检索架构分享"
            slide1.placeholders[1].text = "四路混合召回与结构化条件过滤"
            notes1 = slide1.notes_slide.notes_text_frame
            notes1.text = "演讲备注：重点强调 2B 槽位切分加 Python 日历引擎的分工。"

            # 第 2 页：文本框 + 表格
            slide2_layout = prs.slide_layouts[5]
            slide2 = prs.slides.add_slide(slide2_layout)
            slide2.shapes.title.text = "评测指标对比"
            table_shape = slide2.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(5), Inches(1.5))
            table = table_shape.table
            table.cell(0, 0).text = "阶段"
            table.cell(0, 1).text = "Hit@1"
            table.cell(1, 0).text = "OCR + 条件过滤"
            table.cell(1, 1).text = "0.90"

            prs.save(str(pptx_path))

            result = extract_text(pptx_path)
            self.assertEqual(result.status, "success")
            self.assertEqual(result.extractor, "python-pptx")
            self.assertEqual(result.page_count, 2)
            self.assertIn("[slide 1]", result.text)
            self.assertIn("Steward 端侧检索架构分享", result.text)
            self.assertIn("2B 槽位切分加 Python 日历引擎", result.text)
            self.assertIn("OCR + 条件过滤\t0.90", result.text)

            meta = build_document_metadata(
                resolved_path=pptx_path,
                basic_type="document",
                mtime_ns=pptx_path.stat().st_mtime_ns,
                full_text=result.text,
                page_count=result.page_count,
            )
            self.assertEqual(meta.doc_kind, "presentation")
            self.assertEqual(meta.extension, ".pptx")
            self.assertEqual(meta.page_count, 2)


class ResultPrioritizeAndFoldTests(unittest.TestCase):
    def test_formal_docs_prioritized_ahead_of_raw_json_exports(self):
        raw_json = SearchResult(
            path="/Users/demo/Documents/Data_from_Claude/conversations.json",
            score=1.82,
            chunk_index=12,
            text="问：手机网页怎么做屏幕适配？答：可以用 vw 和 postcss 插件转换。",
        )
        formal_md = SearchResult(
            path="/Users/demo/Documents/个人技术文档输出/VW 移动端响应式实现原理.md",
            score=-1.14,
            chunk_index=0,
            text="VW 移动端响应式实现原理：基于视口宽度的布局方案与兼容细节。",
        )
        results = _prioritize_and_fold_results(
            "手机网页怎么做屏幕适配",
            [raw_json, formal_md],
            requested_doc_kinds=[],
        )
        self.assertEqual([r.path for r in results], [formal_md.path, raw_json.path])
        # 两份文件并非同源副本，JSON 是排名退后，而不是错误挂进 Markdown 的 folded_paths
        self.assertEqual(results[0].folded_paths, [])

    def test_json_remains_top1_fallback_when_no_formal_doc_matches(self):
        only_json = SearchResult(
            path="/Users/demo/Documents/Data_from_Claude/conversations.json",
            score=0.95,
            chunk_index=3,
            text="这是一段只存在于聊天导出 JSON 里、从未整理成独立笔记的历史讨论。",
        )
        results = _prioritize_and_fold_results("只存在于聊天里的讨论", [only_json])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].path, only_json.path)

        # 但负分的弱相关擦边球 JSON（如近领域负例 X07/X11）不允许出来当兜底误报；
        # 除非文件名本身完整匹配查询词（如直接搜 "memories" 找 memories.json）。
        weak_noise_json = SearchResult(
            path="/Users/demo/Documents/Data_from_Claude/conversations.json",
            score=-0.85,
            chunk_index=9,
            text="顺带提了一嘴量子计算这个名词。",
        )
        self.assertEqual(_prioritize_and_fold_results("量子计算入门", [weak_noise_json]), [])

        exact_name_json = SearchResult(
            path="/Users/demo/Documents/Data_from_Claude/memories.json",
            score=-1.20,
            chunk_index=0,
            text="{}",
        )
        self.assertEqual(len(_prioritize_and_fold_results("memories", [exact_name_json])), 1)

    def test_explicit_json_request_preserves_json_rank(self):
        raw_json = SearchResult(
            path="/Users/demo/Documents/Data_from_Claude/conversations.json",
            score=2.5,
            chunk_index=1,
            text="Claude 导出的原始对话 JSON 数据结构示例。",
        )
        formal_md = SearchResult(
            path="/Users/demo/Documents/笔记/数据备份说明.md",
            score=0.2,
            chunk_index=0,
            text="如何导出 Claude 数据备份。",
        )
        by_kind = _prioritize_and_fold_results(
            "Claude 对话记录",
            [raw_json, formal_md],
            requested_doc_kinds=["json"],
        )
        self.assertEqual(by_kind[0].path, raw_json.path)

        by_word = _prioritize_and_fold_results(
            "Claude 导出的 json 对话",
            [raw_json, formal_md],
            requested_doc_kinds=[],
        )
        self.assertEqual(by_word[0].path, raw_json.path)

    def test_same_directory_same_stem_twins_are_folded(self):
        md_doc = SearchResult(
            path="/Users/demo/Documents/个人技术文档输出/React Native环境配置及模拟器启动脚手架.md",
            score=2.22,
            chunk_index=0,
            text="# React Native 环境配置\n安装 Xcode 与 Android Studio 模拟器。",
        )
        other_md = SearchResult(
            path="/Users/demo/Documents/个人技术文档输出/RMA项目工程化方案.md",
            score=1.95,
            chunk_index=1,
            text="RMA 项目脚手架目录约定。",
        )
        pdf_twin = SearchResult(
            path="/Users/demo/Documents/个人技术文档输出/React Native环境配置及模拟器启动脚手架.pdf",
            score=1.51,
            chunk_index=0,
            text="React Native 环境配置 安装 Xcode 与 Android Studio 模拟器（PDF 导出分页差异）。",
        )
        results = _prioritize_and_fold_results(
            "个人技术文档输出里 React Native 相关的文档",
            [md_doc, other_md, pdf_twin],
        )
        self.assertEqual([r.path for r in results], [md_doc.path, other_md.path])
        self.assertEqual(results[0].folded_paths, [pdf_twin.path])

    def test_exact_chunk_duplicates_fold_but_periodic_templates_do_not(self):
        shared_chunk = (
            "电子发票（普通发票）发票号码：25952000000088889999 开票日期：2025年11月18日 "
            "购买方名称：雷克沙电子（深圳）有限公司 销售方名称：深圳市一路腾飞餐饮管理有限公司桂湾分公司 价税合计：170.00元"
        )
        inv_a = SearchResult(
            path="/Users/demo/Downloads/报销相关/团建发票2.pdf",
            score=2.1,
            chunk_index=0,
            text=shared_chunk,
        )
        inv_b = SearchResult(
            path="/Users/demo/Downloads/四季度发票/深圳市一路腾飞餐饮管理有限公司_170元.pdf",
            score=2.0,
            chunk_index=0,
            text=shared_chunk,
        )
        q1_sheet = SearchResult(
            path="/Users/demo/Downloads/2026一季度发票/26年Q1应用后台研发经费申请-雷克沙.xlsx",
            score=1.8,
            chunk_index=0,
            text=(
                "[sheet: Sheet1]\n部门名称\t应用后台研发部\t申请季度\t2026年Q1\t"
                "费用用途说明：部门日常研发协作、技术书籍采购及团队建设活动经费预算明细表（雷克沙电子深圳有限公司）"
            ),
        )
        q2_sheet = SearchResult(
            path="/Users/demo/Downloads/2025二季度发票/25年Q2应用后台研发经费申请-雷克沙.xlsx",
            score=1.7,
            chunk_index=0,
            text=(
                "[sheet: Sheet1]\n部门名称\t应用后台研发部\t申请季度\t2025年Q2\t"
                "费用用途说明：部门日常研发协作、技术书籍采购及团队建设活动经费预算明细表（雷克沙电子深圳有限公司）"
            ),
        )
        results = _prioritize_and_fold_results(
            "经费申请与团建发票",
            [inv_a, inv_b, q1_sheet, q2_sheet],
        )
        # 完全一致的同一张发票折叠为 1 条；高度相似但季度不同的两份预算表绝不误折
        self.assertEqual([r.path for r in results], [inv_a.path, q1_sheet.path, q2_sheet.path])
        self.assertEqual(results[0].folded_paths, [inv_b.path])
        self.assertEqual(results[1].folded_paths, [])
        self.assertEqual(results[2].folded_paths, [])


class DecoupledChunkAndEmbeddingIndexTests(unittest.TestCase):
    def test_formal_book_keeps_all_chunks_and_raw_json_keeps_full_fts_with_capped_vectors(self):
        import json
        from dataclasses import dataclass
        import numpy as np
        from steward.document_index import DocumentIndex
        from steward.indexing import build_index

        @dataclass
        class _DummyModelInfo:
            model_name: str = "dummy-bge"
            dimension: int = 4
            normalized: bool = True

        class _DummyEmbedder:
            info = _DummyModelInfo()

            def embed_documents(self, texts):
                return np.ones((len(texts), 4), dtype=np.float32) * 0.5

        with tempfile.TemporaryDirectory() as tmpdir:
            docs_dir = Path(tmpdir) / "docs"
            docs_dir.mkdir()
            db_path = Path(tmpdir) / "test.db"

            # 1. 构造一本 ~620 个 chunk 的正式长文档（超过旧版 500 上限，低于新正式文档 2000 上限）
            book_paragraphs = [
                f"第 {i} 章正文：" + ("长期指数投资与资产配置再平衡原理详解。" * 38)
                for i in range(620)
            ]
            book_path = docs_dir / "Bogleheads_Guide.txt"
            book_path.write_text("\n\n".join(book_paragraphs), encoding="utf-8")

            # 2. 构造一份 >500 个 chunk 的原始 JSON 备份，并在末尾放一个独有罕见词验证全文 FTS 不漏段
            json_records = [
                {"idx": i, "content": ("历史对话归档记录内容填充段落文本。" * 42)}
                for i in range(620)
            ]
            json_records[-1]["content"] += " 独有罕见锚点词_ZETA9981 "
            json_path = docs_dir / "conversations.json"
            json_path.write_text(json.dumps(json_records, ensure_ascii=False), encoding="utf-8")

            stats = build_index(
                docs_dir,
                _DummyEmbedder(),
                db_path=db_path,
                ignore_file=Path(tmpdir) / "ignore.txt",
            )
            self.assertEqual(stats["indexed_files"], 2)
            self.assertGreater(stats["chunk_count"], stats["embedded_chunk_count"])

            with DocumentIndex(db_path) as index:
                # 正式书籍：chunks 数 == embeddings 数 > 500（零删减，全量向量化）
                book_counts = index.connection.execute(
                    """
                    SELECT COUNT(c.id) AS total_c, COUNT(e.chunk_id) AS embed_c
                    FROM documents d
                    JOIN extractions x ON x.document_id = d.id
                    JOIN chunks c ON c.extraction_id = x.id
                    LEFT JOIN embeddings e ON e.chunk_id = c.id
                    WHERE d.path LIKE '%Bogleheads_Guide.txt'
                    """
                ).fetchone()
                self.assertGreater(book_counts["total_c"], 550)
                self.assertEqual(book_counts["total_c"], book_counts["embed_c"])

                # 原始 JSON：完整保留 >550 个连续 chunks，但只对 500 个生成向量；且全量 FTS 能搜到末尾罕见词
                json_counts = index.connection.execute(
                    """
                    SELECT COUNT(c.id) AS total_c, COUNT(e.chunk_id) AS embed_c
                    FROM documents d
                    JOIN extractions x ON x.document_id = d.id
                    JOIN chunks c ON c.extraction_id = x.id
                    LEFT JOIN embeddings e ON e.chunk_id = c.id
                    WHERE d.path LIKE '%conversations.json'
                    """
                ).fetchone()
                self.assertGreater(json_counts["total_c"], 550)
                self.assertEqual(json_counts["embed_c"], 500)

                fts_hits = index.search_keyword_chunks('"独有罕见锚点词_ZETA9981"')
                self.assertEqual(len(fts_hits), 1)


if __name__ == "__main__":
    unittest.main()
