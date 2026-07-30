from pathlib import Path
from src.utils.file_io import load_config, save_json
from src.preprocess.chunk_splitter import process_all_pdf
from src.retrieval.vector_store import build_vector_db
from src.utils.logger import logger

cfg = load_config()

def main():
    # 1. 读取所有PDF路径
    pdf_dir = Path(cfg["pdf_folder"])
    pdf_paths = [str(pdf_dir / name) for name in cfg["pdf_files"]]
    
    # 2. 解析+清洗+分块全部文档
    logger.info("开始预处理PDF文档...")
    all_chunks = process_all_pdf(pdf_paths)
    logger.info(f"全部文档分块完成，总块数：{len(all_chunks)}")
    
    # 3. 保存分块元数据本地文件
    save_json(all_chunks, cfg["chunk_save_path"])
    
    # 4. 构建Chroma向量库
    logger.info("开始构建向量索引库...")
    build_vector_db(all_chunks)
    logger.info("索引构建全部完成！")

if __name__ == "__main__":
    main()