from rag_retrieval import Reranker
from src.utils.file_io import load_config
from src.generation.llm_client import chat,llm_infer
import numpy as np
from src.utils.logger import logger
from src.retrieval.embedding import get_text_embedding

cfg = load_config()
rerank_model_name = cfg["rerank_model"]
rerank_top_n = cfg["rerank_top_n"]
# 两级重排配置
STAGE1_THRESHOLD = cfg.get("stage1_rerank_threshold", 0.05)
STAGE1_MAX_CAND = cfg.get("stage1_max_candidate", 12)
ENABLE_STAGE2 = cfg.get("stage2_llm_rerank", True)
CONTENT_W = cfg.get("stage1_content_weight", 0.7)
SECTION_W = cfg.get("stage1_section_weight", 0.3)
MMR_LAMBDA = cfg.get("mmr_lambda", 0.4)
_reranker = None
def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = Reranker(rerank_model_name,dtype='fp16',verbose=0)
    return _reranker

def stage1_coarse_rerank(query: str, candidates: list[dict]) -> list[tuple[dict, float]]:
    if not candidates:
        return []
    ranker = get_reranker()

    content_pairs = []
    section_pairs = []
    for cand in candidates:
        q = query.strip()
        # 正文pair
        doc_content = "文本是" + cand["content"].strip()
        content_pairs.append([q, doc_content])
        # 章节标题pair
        sec_text = "章节标题：" + cand["section"].strip()
        section_pairs.append([q, sec_text])

    # 批量打分
    content_scores = ranker.compute_score(content_pairs)
    section_scores = ranker.compute_score(section_pairs)

    # 加权融合双分数
    scored_pairs = []
    for idx, cand in enumerate(candidates):
        s_content = content_scores[idx]
        s_section = section_scores[idx]
        fuse_score = CONTENT_W * s_content + SECTION_W * s_section
        scored_pairs.append((cand, fuse_score))

    # 过滤低于阈值的低相关样本
    filter_pairs = [(item, s) for item, s in scored_pairs if s >= STAGE1_THRESHOLD]
    # 按融合分数降序，限制进入二级的最大数量
    filter_pairs.sort(key=lambda x: x[1], reverse=True)
    return filter_pairs[:STAGE1_MAX_CAND]

def _cos_sim(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    dot = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))

def stage2_mmr_diversity_rerank(coarse_items: list[tuple[dict, float]], top_k: int) -> list[dict]:
    if not coarse_items:
        return []
    if top_k <= 0:
        return [item for item, _ in coarse_items]

    #预计算所有候选文本Embedding
    candidate_embeds = []
    candidate_items = []
    candidate_rel_scores = []
    for item, rel_score in coarse_items:
        text = f"{item['section']}\n{item['content']}"
        emb = np.array(get_text_embedding(text))  # 【关键】替换成你项目内embedding函数
        candidate_embeds.append(emb)
        candidate_items.append(item)
        candidate_rel_scores.append(rel_score)

    candidate_embeds = np.array(candidate_embeds)
    selected_idx = []
    remaining_idx = list(range(len(coarse_items)))

    # 贪心选择top_k条
    for _ in range(top_k):
        if not remaining_idx:
            break
        mmr_scores = []
        for idx in remaining_idx:
            rel = candidate_rel_scores[idx]
            if not selected_idx:
                sim_max = 0.0
            else:
                sims = [_cos_sim(candidate_embeds[idx], candidate_embeds[s]) for s in selected_idx]
                sim_max = max(sims)
            mmr = rel - MMR_LAMBDA * sim_max
            mmr_scores.append(mmr)

        # 选出MMR最高的索引
        best_pos = int(np.argmax(mmr_scores))
        best_idx = remaining_idx.pop(best_pos)
        selected_idx.append(best_idx)

    # 映射回文档对象
    result = [candidate_items[i] for i in selected_idx]
    return result

def rerank_candidates(query: str, candidates: list):
    coarse_scored = stage1_coarse_rerank(query, candidates)
    logger.info(f"一级粗排：输入{len(candidates)}条，阈值过滤后剩余{len(coarse_scored)}条进入精排")
    if not coarse_scored:
        logger.warning("粗排后无有效候选，直接返回空")
        return []
    if not ENABLE_STAGE2:
        coarse_sorted = [item for item, _ in coarse_scored]
        return coarse_sorted[:rerank_top_n]
    fine_sorted = stage2_mmr_diversity_rerank(coarse_scored, rerank_top_n)
    logger.info(f"二级精排完成，最终选取前{rerank_top_n}条证据")
    return fine_sorted[:rerank_top_n]