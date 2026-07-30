from openai import OpenAI
from src.utils.file_io import load_config
from src.utils.logger import logger

cfg = load_config()
llm_temp = cfg["llm_temperature"]
max_tokens = cfg["max_output_tokens"]

_openai_client = None

def get_openai_client():
    global _openai_client
    if _openai_client is not None:
        return _openai_client
    
    api_cfg = cfg.get("llm_api", {})
    api_key = api_cfg.get("api_key", "")
    base_url = api_cfg.get("base_url", "https://api.openai.com/v1")
    model_name = api_cfg.get("model_name", "gpt-3.5-turbo")

    if not api_key:
        logger.error("未配置 llm_api.api_key，无法调用LLM接口")
        raise ValueError("缺少API Key，请检查config.yaml配置")

    _openai_client = OpenAI(
        api_key=api_key,
        base_url=base_url
    )
    return _openai_client


def llm_infer(prompt: str):
    try:       
            client = get_openai_client()
            api_cfg = cfg.get("llm_api", {})
            model = api_cfg.get("model_name", "gpt-3.5-turbo")
            print(model)
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=llm_temp,
                max_tokens=max_tokens,
                extra_body={"thinking": {"type": "disabled"}}
            )
            answer = resp.choices[0].message.content
            return answer

    except Exception as e:
        logger.error(f"LLM调用失败: {str(e)}")
        return "大模型调用异常，无法生成回答"
    
from transformers import AutoModelForCausalLM, AutoTokenizer
model_dir = "./Qwen3.5-2B"

def chat(user_text,histry_input=None):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    device_map="auto",
    trust_remote_code=True)
    messages = [
            {"role": "system", "content": "你是一个专业的助手，请按照要求完成任务。"},
        ]
    if histry_input:
        messages.append({"role": "user", "content": histry_input})
        messages.append({"role": "assistant", "content": "我阅读了待打分片段列表，并思考了与用户问题的相关性。下面需要我做什么？"})
    messages.append({"role": "user", "content": user_text})
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    outputs = model.generate(
            **inputs,
            max_new_tokens=512,
        )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response