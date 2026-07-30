import pymupdf as fitz
from pathlib import Path
from src.utils.logger import logger
from src.utils.file_io import load_config

cfg = load_config()
FILTER_HF = cfg.get("remove_header_footer", True)

def get_largest_font_title(page: fitz.Page) -> str:
    max_font_size = 0.0
    best_title = "无章节"
    # 读取带字体信息的文本字典
    text_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
    for block in text_dict["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            line_full_text = ""
            current_max_font_in_line = 0.0
            # 遍历行内所有文字span
            for span in line["spans"]:
                line_full_text += span["text"]
                if span["size"] > current_max_font_in_line:
                    current_max_font_in_line = span["size"]
            line_full_text = line_full_text.strip()
            # 过滤无效短文本、纯数字、页码
            if len(line_full_text) < 4 or line_full_text.isdigit():
                continue
            # 更新全局最大字号标题
            if current_max_font_in_line > max_font_size:
                max_font_size = current_max_font_in_line
                best_title = line_full_text
    return best_title

def parse_pdf(pdf_path: str):
    pdf_path = Path(pdf_path)
    doc = fitz.open(pdf_path)
    all_pages = []
    filename = pdf_path.name

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_num = page_idx + 1

        raw_text = ""
        if FILTER_HF:
            # 坐标裁剪页眉(顶部10%)、页脚(底部10%)
            page_rect = page.rect
            header_h = page_rect.height * 0.10
            footer_h = page_rect.height * 0.10
            body_rect = fitz.Rect(
                page_rect.x0, page_rect.y0 + header_h,
                page_rect.x1, page_rect.y1 - footer_h
            )
            raw_text = page.get_text(clip=body_rect)
        else:
            raw_text = page.get_text()

        if not raw_text.strip():
            continue

        # 核心替换：不再读取目录，取页面字号最大文本作为section
        section = get_largest_font_title(page)

        all_pages.append({
            "filename": filename,
            "page": page_num,
            "section": section,
            "raw_text": raw_text
        })
    doc.close()
    logger.info(f"解析完成 {filename}，过滤页眉页脚后有效页数：{len(all_pages)}")
    return all_pages