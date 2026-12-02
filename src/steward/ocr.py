"""本地 OCR：输入图片或 PDF 路径，返回识别出的文字（OCR 可行性验证的原型）。

这个模块故意不依赖索引、数据库和 extractors，只做一件事：路径进、文字出。
这样以后图片业务也能直接调用，不用绕道文档索引。

识别引擎用 macOS 自带的 Vision 框架：
- 模型随系统提供，不需要下载，识别过程也不联网。
- 代价是只能在 macOS 上运行。其他平台会抛 OcrUnavailableError，
  调用方可以把它当作“这台机器没有 OCR”来处理。
- 为什么选它、和 RapidOCR 的对比数据，见 docs/ocr_spike_report.md。

隐私提醒：返回的文字可能包含身份证号、住址等敏感内容。
本模块不写日志、不落盘，调用方也不要把返回值打印到日志里。
"""

from pathlib import Path


# 渲染 PDF 页面时用的分辨率。对比测试用的就是 200，换算下来每页渲染约 0.1 秒。
# 再高不一定更准，还会增加耗时和内存。
DEFAULT_PDF_DPI = 200

# 需要识别的语言。顺序有意义：排在前面的语言优先。
# 这批文件以简体中文为主，夹杂英文和数字。
RECOGNITION_LANGUAGES = ["zh-Hans", "en-US"]

# 当图片处理的后缀，由系统的图片解码器读取（目前只实测过 PNG）。
IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".heic",
    ".heif",
    ".tif",
    ".tiff",
    ".bmp",
    ".gif",
    ".webp",
}


class OcrUnavailableError(RuntimeError):
    """当前环境用不了 OCR（不是 macOS，或者没装 pyobjc-framework-Vision）。"""


class OcrFailedError(RuntimeError):
    """文件读不了，或者 Vision 处理这张图时报错。"""


def _load_vision():
    """按需导入 Vision 相关模块。

    放在函数里而不是文件顶部，有两个原因：
    1. 在 Windows/Linux 上 `import steward.ocr` 不会直接报错。
    2. 这些模块加载较慢，不用 OCR 的命令不用白白等待。
    """

    try:
        import objc
        import Vision
        from Foundation import NSData, NSDictionary, NSURL
    except ImportError as exc:
        raise OcrUnavailableError(
            "OCR 需要 macOS 和 pyobjc-framework-Vision"
        ) from exc
    return objc, Vision, NSData, NSDictionary, NSURL


def _recognize(vision, handler):
    """用一个已经装好图片的 handler 跑识别，返回按行拼好的文字。"""

    return "\n".join(text for text, _middle, _left in _recognize_lines(vision, handler))


def _recognize_lines(vision, handler):
    """跑识别，返回每一行的 (文字, 垂直中线, 左边缘)。

    位置是 0-1 之间的比例，从图片左上角算起。按页合并时要靠它把 OCR 补的行
    插回页面上对应的位置。

    为什么给中线而不是上边缘：合并时要判断"这行字在文字层某个段落的上面还是下面"。
    跟段落在同一行的字（比如"开票日期："后面的日期），上边缘和段落的上边缘几乎
    相等，Vision 的框又带一点边距，用上边缘比，差零点几个点就会排到标签前面去。
    中线一定在同一行段落的上边缘下方，比较结果是稳定的。
    """

    request = vision.VNRecognizeTextRequest.alloc().init()
    # accurate 比 fast 慢一些；对比测试用的就是 accurate，fast 没有测过。
    request.setRecognitionLevel_(vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(RECOGNITION_LANGUAGES)
    request.setUsesLanguageCorrection_(True)

    # 这是 Objective-C 的写法：错误通过“输出参数”带回来。
    # pyobjc 把它转成了 Python 的双返回值，传入的 None 只是占位。
    ok, error = handler.performRequests_error_([request], None)
    if not ok:
        # 错误描述里可能带文件路径，这里只留错误码。
        code = error.code() if error is not None else "unknown"
        raise OcrFailedError(f"Vision 识别失败，错误码: {code}")

    lines = []
    for observation in request.results() or []:
        # 每一行可能有多个候选结果，取第一个（可信度最高）。
        candidates = observation.topCandidates_(1)
        if not candidates:
            continue
        # boundingBox 是 0-1 的比例，但原点在图片**左下角**（苹果的坐标习惯），
        # y 往上增大。换成从上往下算：中线 = 1 - (y + 高度 / 2)。
        box = observation.boundingBox()
        middle = 1.0 - (box.origin.y + box.size.height / 2)
        lines.append((str(candidates[0].string()), middle, box.origin.x))
    return lines


def ocr_image(image_path):
    """识别一张图片，返回文字。图里没有字时返回空字符串。"""

    objc, vision, _, nsdict, nsurl = _load_vision()
    path = Path(image_path).expanduser()
    if not path.is_file():
        raise OcrFailedError("图片文件不存在")

    # autorelease_pool：Objective-C 对象要到这个“池子”结束才释放。
    # 批量处理时如果不加，内存会一页一页涨上去。
    # 注意 options 必须传原生 NSDictionary.dictionary() 而不能传 Python 的 {}：
    # PyObjC 13 把 {} 包装成 OC_PythonDictionary 代理后，Vision 内部查不存在的
    # 可选键时会触发 KeyError -> NSInvalidArgumentException (key does not exist)。
    with objc.autorelease_pool():
        url = nsurl.fileURLWithPath_(str(path))
        handler = vision.VNImageRequestHandler.alloc().initWithURL_options_(
            url, nsdict.dictionary()
        )
        return _recognize(vision, handler)


def ocr_pdf_page(page, dpi=DEFAULT_PDF_DPI):
    """识别 PDF 里的一页，返回文字。page 是 pymupdf 已经打开的页面对象。"""

    return "\n".join(text for text, _middle, _left in ocr_pdf_page_lines(page, dpi=dpi))


def ocr_pdf_page_lines(page, dpi=DEFAULT_PDF_DPI):
    """识别 PDF 里的一页，返回每一行的 (文字, 垂直中线, 左边缘)。

    位置已经换算成 PDF 页面坐标（单位是点，从页面左上角算起），跟 pymupdf
    读文字层时给出的坐标是同一套，可以直接比较谁在上、谁在下。

    给 extractors.py 按页合并用的：它已经打开了 PDF、读过每页的文字层，
    只需要对要补 OCR 的那几页调用，不用整份重新打开。
    """

    import pymupdf

    objc, vision, nsdata, nsdict, _ = _load_vision()
    # 图片只放在内存里，不写临时文件。这些页面可能是证件扫描件，
    # 不落盘就不用操心清理，也避免进程崩溃后残留在磁盘上。
    png_bytes = page.get_pixmap(dpi=dpi).tobytes("png")
    with objc.autorelease_pool():
        data = nsdata.dataWithBytes_length_(png_bytes, len(png_bytes))
        handler = vision.VNImageRequestHandler.alloc().initWithData_options_(
            data, nsdict.dictionary()
        )
        lines = _recognize_lines(vision, handler)
    # PyMuPDF 默认会缓存解码过的内容，长 PDF 会越涨越高。
    # 实测 121 页的文件：不清理时涨到约 700MB，每页清一次稳定在约 300MB。
    pymupdf.TOOLS.store_shrink(100)

    # 渲染出来的图片正好覆盖整个页面，比例乘以页面宽高就是页面坐标。
    # 页面设置了旋转（横放的扫描件）时，两套坐标可能对不上，补进来的行位置
    # 会不准，但内容不会丢——位置只影响顺序。
    width, height = page.rect.width, page.rect.height
    return [(text, middle * height, left * width) for text, middle, left in lines]


def ocr_pdf(pdf_path, dpi=DEFAULT_PDF_DPI, max_pages=None):
    """把 PDF 的每一页渲染成图片再识别，返回全部文字。

    页与页之间用空行隔开。
    max_pages 可以限制最多处理多少页，防止几百页的扫描件拖住批处理。
    """

    # pymupdf 已经是项目依赖（extractors.py 在用），这里不算新增。
    import pymupdf

    _load_vision()  # 提前检查环境，不能用 OCR 时在打开文件之前就报错
    path = Path(pdf_path).expanduser()
    if not path.is_file():
        raise OcrFailedError("PDF 文件不存在")

    page_texts = []
    try:
        document = pymupdf.open(path)
    except Exception as exc:
        raise OcrFailedError(f"PDF 打不开: {type(exc).__name__}") from exc

    # with 保证中途出错也会关闭文件。
    with document:
        for index, page in enumerate(document):
            if max_pages is not None and index >= max_pages:
                break
            page_texts.append(ocr_pdf_page(page, dpi=dpi))
    return "\n\n".join(page_texts)


def ocr_file(file_path):
    """最常用的入口：按后缀自动判断是图片还是 PDF，返回文字。"""

    path = Path(file_path).expanduser()
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return ocr_pdf(path)
    if suffix in IMAGE_EXTENSIONS:
        return ocr_image(path)
    raise OcrFailedError(f"不支持的文件类型: {suffix or '(无扩展名)'}")


if __name__ == "__main__":
    # 手动试用：python -m steward.ocr 某文件.pdf
    # 结果直接打印到终端，试用敏感文件时注意别重定向到日志里。
    import sys

    if len(sys.argv) != 2:
        sys.exit("用法: python -m steward.ocr <图片或 PDF 路径>")
    print(ocr_file(sys.argv[1]))
