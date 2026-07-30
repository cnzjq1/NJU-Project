from src.retrieval.vector_store import dense_retrieve
from src.retrieval.bm25_retriever import bm25_retrieve
from src.utils.file_io import load_config
from src.retrieval.embedding import get_text_embedding
from src.retrieval.query_expand import get_hyde_dual_query
import numpy as np
from src.utils.logger import logger

cfg = load_config()
fusion_top_n = cfg["fusion_top_n"]
RRF_K = cfg.get("rrf_k", 60)
DENSE_W = cfg.get("dense_weight", 0.6)
BM25_W = cfg.get("bm25_weight", 0.4)
DEDUP_THRESHOLD = cfg.get("dedup_sim_threshold", 0.95)
META_BONUS = cfg.get("meta_weight_bonus", 0.08)

def min_max_norm(scores: list[float]) -> list[float]:
    if len(scores) == 0:
        return []
    min_s = min(scores)
    max_s = max(scores)
    if max_s - min_s < 1e-8:
        return [0.0 for _ in scores]
    return [(s - min_s) / (max_s - min_s) for s in scores]

def calc_rrf_score(rank_map: dict[str, int], text_key: str) -> float:
    if text_key not in rank_map:
        return 0.0
    r = rank_map[text_key]
    return 1.0 / (RRF_K + r)

def semantic_deduplicate(candidates: list[dict]) -> list[dict]:
    if len(candidates) <= 1:
        return candidates
    chunk_embeds = []
    emb_cache = {}

    for item in candidates:
        text = item["content"].strip()
        if text in emb_cache:
            emb = emb_cache[text]
        else:
            emb = item.get("embedding", get_text_embedding(item["content"]))
            emb_cache[text] = emb
        chunk_embeds.append(emb)

    keep_idx = []
    for i in range(len(candidates)):
        keep = True
        for j in keep_idx:
            sim = np.dot(chunk_embeds[i], chunk_embeds[j])
            if sim >= DEDUP_THRESHOLD:
                keep = False
                break
        if keep:
            keep_idx.append(i)
    return [candidates[i] for i in keep_idx]

def fusion_search(query: str):
    origin_q, hyde_q = get_hyde_dual_query(query)

    dense_origin = dense_retrieve(origin_q)
    bm25_origin = bm25_retrieve(origin_q)
    dense_hyde = dense_retrieve(hyde_q)
    bm25_hyde = bm25_retrieve(hyde_q)

    all_raw_items = dense_origin + bm25_origin + dense_hyde + bm25_hyde

    # 构建rank映射用于RRF打分
    dense_origin_rank = {item["content"].strip(): idx for idx, item in enumerate(dense_origin)}
    bm25_origin_rank = {item["content"].strip(): idx for idx, item in enumerate(bm25_origin)}
    dense_hyde_rank = {item["content"].strip(): idx for idx, item in enumerate(dense_hyde)}
    bm25_hyde_rank = {item["content"].strip(): idx for idx, item in enumerate(bm25_hyde)}

    # 收集所有原始分数用于归一化
    all_dense_scores = []
    all_bm25_scores = []
    for item in dense_origin + dense_hyde:
        all_dense_scores.append(-item["score"])
    for item in bm25_origin + bm25_hyde:
        all_bm25_scores.append(item["score"])

    dense_norm = min_max_norm(all_dense_scores)
    bm25_norm = min_max_norm(all_bm25_scores)

    # 构建文本key -> 归一化分数映射
    dense_score_map = {}
    bm25_score_map = {}
    idx = 0
    for item in dense_origin + dense_hyde:
        key = item["content"].strip()
        dense_score_map[key] = dense_norm[idx]
        idx += 1
    idx = 0
    for item in bm25_origin + bm25_hyde:
        key = item["content"].strip()
        bm25_score_map[key] = bm25_norm[idx]
        idx += 1

    all_candidate_dict = {}
    for item in all_raw_items:
        txt_key = item["content"].strip()
        if txt_key not in all_candidate_dict:
            all_candidate_dict[txt_key] = item.copy()
            all_candidate_dict[txt_key]["weight_fusion_score"] = 0.0
            all_candidate_dict[txt_key]["rrf_total_score"] = 0.0
        else:

            if "embedding" not in all_candidate_dict[txt_key] and "embedding" in item:
                all_candidate_dict[txt_key]["embedding"] = item["embedding"]
        cand = all_candidate_dict[txt_key]

        d_score = dense_score_map.get(txt_key, 0.0)
        b_score = bm25_score_map.get(txt_key, 0.0)
        weight_score = DENSE_W * d_score + BM25_W * b_score

        in_dense = txt_key in dense_origin_rank or txt_key in dense_hyde_rank
        in_bm25 = txt_key in bm25_origin_rank or txt_key in bm25_hyde_rank
        if in_dense and in_bm25:
            weight_score += META_BONUS
        cand["weight_fusion_score"] = weight_score


        rrf1 = calc_rrf_score(dense_origin_rank, txt_key)
        rrf2 = calc_rrf_score(bm25_origin_rank, txt_key)
        rrf3 = calc_rrf_score(dense_hyde_rank, txt_key)
        rrf4 = calc_rrf_score(bm25_hyde_rank, txt_key)
        cand["rrf_total_score"] = rrf1 + rrf2 + rrf3 + rrf4


    candidates_list = list(all_candidate_dict.values())
    candidates_list.sort(key=lambda x: (x["weight_fusion_score"], x["rrf_total_score"]), reverse=True)
    dedup_candidates = semantic_deduplicate(candidates_list)
    final_res = dedup_candidates[:fusion_top_n]

    logger.info(
        f"HyDE四路混合融合完成，原始候选{len(candidates_list)}条，语义去重后{len(dedup_candidates)}条，输出前{fusion_top_n}条"
    )
    return final_res