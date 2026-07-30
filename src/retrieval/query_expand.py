from src.generation.llm_client import chat
from src.utils.file_io import load_config
from src.utils.logger import logger

cfg = load_config()
ENABLE_HYDE = cfg.get("enable_hyde", True)
HYDE_TEMP = cfg.get("hyde_temperature", 0.3)
HYDE_MAX_TOKENS = cfg.get("hyde_max_tokens", 384)
HYDE_PROMPT_TPL = cfg.get("hyde_prompt", "请根据用户问题，撰写一段详细、客观、专业的回答文本，不要分点、不要解释，仅输出正文内容：\n用户问题：{query}")


def hyde_expand_query(raw_query: str) -> str:
    if not ENABLE_HYDE:
        return raw_query.strip()

    try:

        prompt = HYDE_PROMPT_TPL.format(query=raw_query.strip())

        virtual_doc = chat(prompt).strip()
        if not virtual_doc:
            logger.warning("HyDE生成虚拟文档为空，降级使用原始query")
            return raw_query.strip()


        expand_query = f"{raw_query} {virtual_doc}"
        logger.info(f"HyDE扩展完成，原问题长度:{len(raw_query)}，扩展后长度:{len(expand_query)}")
        return expand_query
    except Exception as e:
        logger.error(f"HyDE查询扩展失败:{str(e)}，降级使用原始query")
        return raw_query.strip()


def get_hyde_dual_query(raw_query: str):
    origin_q = raw_query.strip()
    hyde_q = hyde_expand_query(raw_query)
    print(hyde_q)
    return origin_q, hyde_q