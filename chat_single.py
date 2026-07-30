from src.retrieval.fusion_retrieval import fusion_search
from src.retrieval.rerank import rerank_candidates
from src.generation.prompt_builder import build_rag_prompt
from src.generation.llm_client import llm_infer
from src.utils.logger import logger
import json, os
SAVE_PATH = "rag_output.jsonl"
def single_chat():
    print("===== PDF长文档RAG问答系统 =====")
    query_id_counter=0
    while True:
        query = input("\n请输入问题（输入exit退出）：")
        if query.strip().lower() == "exit":
            break
        if not query.strip():
            continue
        
        logger.info(f"用户提问：{query}")
        candidates = fusion_search(query)
        top_evidences = rerank_candidates(query, candidates)
        prompt = build_rag_prompt(query, top_evidences)
        answer = llm_infer(prompt)
        print("\n===== 回答 =====")
        print(top_evidences)
        print(answer)
        evidence_list = []
        for evi in top_evidences:
            evidence_list.append({
                "page": evi["page"],
                "content": evi["content"]
            })
        output_json = {
            "q_id": f"q_{query_id_counter:03d}",
            "source": top_evidences[0]["filename"] if len(top_evidences) > 0 else "",
            "question": query,
            "answer": answer,
            "top_evidence": evidence_list
        }
        query_id_counter += 1

        # 5. 输出结果
        print("\n===== 回答 =====")
        print(answer)
        with open(SAVE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(output_json, ensure_ascii=False) + "\n")
        print(f"\n本条结果已保存至文件: {os.path.abspath(SAVE_PATH)}")
if __name__ == "__main__":
    single_chat()