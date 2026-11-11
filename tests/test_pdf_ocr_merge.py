"""PDF 按页补 OCR 的测试。

模拟真实语料里那批电子发票：文字层只有栏目名，日期是嵌在页面上的图片。
PDF 现场生成，不碰真实文件。没有 Vision 环境时识别相关的用例自动跳过。
"""

import tempfile
import unittest
from pathlib import Path

import pymupdf

from steward.extractors import (
    _insert_by_position,
    _lines_missing_from_layer,
    _page_needs_ocr,
    extract_text,
)

try:
    import Vision  # noqa: F401

    HAS_VISION = True
except ImportError:
    HAS_VISION = False


def _text_image_png(text):
    """把一行字渲染成 PNG 图片（字在图里，不是文字层）。"""

    doc = pymupdf.open()
    page = doc.new_page(width=360, height=60)
    page.insert_text((10, 40), text, fontname="china-s", fontsize=24)
    png = page.get_pixmap(dpi=200).tobytes("png")
    doc.close()
    return png


def _make_mixed_pdf(path):
    """第 1 页：文字层只有"开票日期"，日期在图片里。第 2 页：纯文字，没有图片。"""

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 80), "开票日期", fontname="china-s", fontsize=20)
    page.insert_image(pymupdf.Rect(50, 100, 410, 160), stream=_text_image_png("2025年02月07日"))
    page2 = doc.new_page()
    page2.insert_text((50, 80), "第二页正文", fontname="china-s", fontsize=20)
    doc.save(path)
    doc.close()


class LineMergeTest(unittest.TestCase):
    """合并规则本身，不需要 Vision。"""

    def test_only_missing_lines_are_added(self):
        layer = "发票号码\n开票日期\n购买方 名称"
        ocr_lines = [(t, i * 10.0, 0.0) for i, t in enumerate(
            ["开票日期", "2025年02月07日", "购买方名称", "。", "2025年02月07日"])]
        # "开票日期"已有；"购买方名称"去掉空格后也算已有；"。"太短；重复行只补一次
        self.assertEqual(_lines_missing_from_layer(ocr_lines, layer), [("2025年02月07日", 10.0)])

    def test_lines_are_inserted_by_position(self):
        blocks = [(10.0, "标题\n"), (50.0, "开票日期\n"), (200.0, "合计\n")]
        missing = [("2025年02月07日", 60.0), ("页眉文字", 0.0), ("页脚文字", 300.0)]
        self.assertEqual(
            _insert_by_position(blocks, missing),
            "页眉文字\n标题\n开票日期\n2025年02月07日\n合计\n页脚文字",
        )

    def test_same_row_line_goes_after_label(self):
        # "开票日期："段落上边缘 50；OCR 认出的日期在同一行，框略高（上边缘 49.5），
        # 中线是 55。用中线比，日期稳定地排在标签后面，不会跑到前面去。
        blocks = [(10.0, "发票号码"), (50.0, "开票日期："), (80.0, "购买方")]
        self.assertEqual(
            _insert_by_position(blocks, [("2025年02月07日", 55.0)]),
            "发票号码\n开票日期：\n2025年02月07日\n购买方",
        )


class TriggerTest(unittest.TestCase):
    """什么样的页会触发 OCR，不需要 Vision。"""

    def _page_with(self, draw):
        doc = pymupdf.open()
        page = doc.new_page()
        draw(page)
        return doc, page

    def test_text_only_page_skips(self):
        doc, page = self._page_with(lambda p: p.insert_text((50, 80), "只有文字", fontname="china-s"))
        self.assertFalse(_page_needs_ocr(page))
        doc.close()

    def test_image_page_triggers(self):
        doc, page = self._page_with(
            lambda p: p.insert_image(pymupdf.Rect(50, 100, 410, 160), stream=_text_image_png("图里的字")))
        self.assertTrue(_page_needs_ocr(page))
        doc.close()

    def test_many_curves_trigger_but_straight_lines_do_not(self):
        def table_lines(p):  # 300 条直线，像表格边框
            for i in range(300):
                p.draw_line((50, 50 + i), (500, 50 + i))
        doc, page = self._page_with(table_lines)
        self.assertFalse(_page_needs_ocr(page))
        doc.close()

        def curves(p):  # 100 个圆，每个由 4 段曲线组成，共 400 段
            for i in range(100):
                p.draw_circle((60 + (i % 10) * 40, 60 + (i // 10) * 40), 10)
        doc, page = self._page_with(curves)
        self.assertTrue(_page_needs_ocr(page))
        doc.close()


@unittest.skipUnless(HAS_VISION, "需要 macOS 和 pyobjc-framework-Vision")
class MixedPdfTest(unittest.TestCase):
    def test_image_text_is_appended_to_text_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "mixed.pdf"
            _make_mixed_pdf(pdf)
            result = extract_text(pdf)

        self.assertEqual(result.status, "success")
        self.assertEqual(result.extractor, "pymupdf+vision-ocr")
        self.assertIn("开票日期", result.text)
        self.assertIn("第二页正文", result.text)
        # 图片里的日期被补进来了；OCR 偶尔会多认/少认空格，比较时去掉空白
        compact = result.text.replace(" ", "")
        self.assertIn("2025年02月07日", compact)
        # 日期图片在"开票日期"下方，按位置插回后应该排在它后面、第二页之前
        self.assertLess(compact.index("开票日期"), compact.index("2025年02月07日"))
        self.assertLess(compact.index("2025年02月07日"), compact.index("第二页正文"))

    def test_text_only_pdf_skips_ocr(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "text.pdf"
            doc = pymupdf.open()
            doc.new_page().insert_text((50, 80), "只有文字", fontname="china-s", fontsize=20)
            doc.save(pdf)
            doc.close()
            result = extract_text(pdf)
        self.assertEqual(result.extractor, "pymupdf")


if __name__ == "__main__":
    unittest.main()
