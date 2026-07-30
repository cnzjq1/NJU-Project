from rank_bm25 import BM25Okapi
from src.utils.file_io import load_json
from src.utils.file_io import load_config

cfg = load_config()
chunk_path = cfg["chunk_save_path"]
top_k_bm25 = cfg["top_k_bm25"]

# 全局加载所有分块
all_chunks = load_json(chunk_path)
tokenized_corpus = [c["content"].split() for c in all_chunks]
bm25 = BM25Okapi(tokenized_corpus)

def bm25_retrieve(query: str):
    tokens = query.split()
    scores = bm25.get_scores(tokens)
    # 按分数倒序取topk
    indexed_score = [(i, s) for i, s in enumerate(scores)]
    indexed_score.sort(key=lambda x: x[1], reverse=True)
    top_idx = [idx for idx, s in indexed_score[:top_k_bm25]]
    
    res = []
    for idx in top_idx:
        chunk = all_chunks[idx]
        res.append({
            "content": chunk["content"],
            "filename": chunk["filename"],
            "page": chunk["page"],
            "section": chunk["section"],
            "score": indexed_score[idx][1]
        })
    return res