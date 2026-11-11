"""steward.ocr 原型的冒烟测试。

测试图片和 PDF 都是现场生成的固定文字，不碰真实文件。
没有 Vision 环境（非 macOS 或没装 pyobjc）时，识别相关的用例会自动跳过。
"""

import tempfile
import unittest
from pathlib import Path

import pymupdf

from steward.ocr import OcrFailedError, OcrUnavailableError, ocr_file


try:
    import Vision  # noqa: F401  只用来判断环境，用不到这个名字

    HAS_VISION = True
except ImportError:
    HAS_VISION = False


# 用 PyMuPDF 内置的中文字体生成文字，这样测试不依赖系统字体。
SAMPLE_TEXT = "居民户口簿 Steward 2026"


def _make_pdf(path, pages=1):
    """生成内容为 SAMPLE_TEXT 的 PDF。ocr_pdf 只看渲染后的图像，不读文字层。"""

    document = pymupdf.open()
    for _ in range(pages):
        page = document.new_page()
        page.insert_text((72, 120), SAMPLE_TEXT, fontname="china-s", fontsize=28)
    document.save(path)
    document.close()


class OcrErrorHandlingTest(unittest.TestCase):
    def test_unsupported_suffix(self):
        with self.assertRaises(OcrFailedError):
            ocr_file("/tmp/whatever.docx")

    def test_missing_pdf_is_reported(self):
        try:
            with self.assertRaises(OcrFailedError):
                ocr_file("/nonexistent/missing.pdf")
        except OcrUnavailableError:
            self.skipTest("当前环境没有 Vision")


@unittest.skipUnless(HAS_VISION, "需要 macOS 和 pyobjc-framework-Vision")
class OcrRecognitionTest(unittest.TestCase):
    def test_pdf_returns_chinese_and_latin(self):
        with tempfile.TemporaryDirectory() as folder:
            pdf_path = Path(folder) / "sample.pdf"
            _make_pdf(pdf_path)
            text = ocr_file(pdf_path)
        self.assertIn("户口", text)
        self.assertIn("Steward", text)

    def test_multi_page_pdf_keeps_every_page(self):
        with tempfile.TemporaryDirectory() as folder:
            pdf_path = Path(folder) / "sample.pdf"
            _make_pdf(pdf_path, pages=2)
            text = ocr_file(pdf_path)
        self.assertEqual(text.count("Steward"), 2)

    def test_image_returns_text(self):
        with tempfile.TemporaryDirectory() as folder:
            pdf_path = Path(folder) / "sample.pdf"
            image_path = Path(folder) / "sample.png"
            _make_pdf(pdf_path)
            with pymupdf.open(pdf_path) as document:
                document[0].get_pixmap(dpi=200).save(image_path)
            text = ocr_file(image_path)
        self.assertIn("户口", text)

    def test_blank_image_returns_empty_string(self):
        with tempfile.TemporaryDirectory() as folder:
            pdf_path = Path(folder) / "blank.pdf"
            image_path = Path(folder) / "blank.png"
            document = pymupdf.open()
            document.new_page()
            document.save(pdf_path)
            document[0].get_pixmap(dpi=100).save(image_path)
            document.close()
            self.assertEqual(ocr_file(image_path), "")


if __name__ == "__main__":
    unittest.main()
