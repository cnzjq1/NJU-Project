from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.utils.file_io import load_config
from src.preprocess.text_cleaner import clean_text, filter_low_info_block
from src.utils.logger import logger

cfg = load_config()
chunk_size = cfg["chunk_size"]
chunk_overlap = cfg["chunk_overlap"]
USE_SECTION_ANCHOR = cfg.get("section_anchor_weight", True)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],
    keep_separator=True  # 保留分隔符，防止句子断裂
)

START_SEPS = {"\n\n", "\n", "。", "！", "？", "，", " ", ""}


def split_page_to_chunks(page_data: dict):
    raw = page_data["raw_text"]
    clean = clean_text(raw)
    if not clean:
        return []
    
    # 分块
    chunks_text = text_splitter.split_text(clean)
    chunk_list = []
    if chunks_text[0][0] in START_SEPS and len(chunks_text[0]) > 1:
        chunks_text = chunks_text[1:]  # 去掉开头的分隔符块
    for chunk_text in chunks_text:
        # 清理后为空，直接跳过
        if chunk_text[0] in START_SEPS and len(chunk_text) > 1:
            chunk_text = chunk_text[1:] 
        chunk_text = chunk_text.strip()
        if not chunk_text:
            continue
        # 过滤低信息量碎片块
        if filter_low_info_block(chunk_text):
            logger.debug(f"丢弃低信息块：{chunk_text[:30]}...")
            continue
        
        chunk_list.append({
            "filename": page_data["filename"],
            "page": page_data["page"],
            "section": page_data["section"],
            "content": chunk_text
        })
    return chunk_list

def process_all_pdf(pdf_path_list):
    from src.preprocess.pdf_parser import parse_pdf
    all_chunks = []
    for pdf_path in pdf_path_list:
        page_list = parse_pdf(pdf_path)
        for idx, page in enumerate(page_list):
            logger.info(f"正在处理第{idx+1}页分块，章节：{page['section'][:20]}")
            chunks = split_page_to_chunks(page)
            all_chunks.extend(chunks)
    logger.info(f"文档分块完成，过滤噪声碎片后总块数：{len(all_chunks)}")
    return all_chunks