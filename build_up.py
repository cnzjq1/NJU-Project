from transformers import AutoModelForCausalLM, AutoTokenizer
from modelscope import snapshot_download


model_dir = snapshot_download('Qwen/Qwen3.5-2B', local_dir="./Qwen3.5-2B")


tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    device_map="auto",
    trust_remote_code=True
)


def chat(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=512
    )
    # 只取出新增回答文本，剔除输入prompt
    result = tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
    return result


if __name__ == "__main__":
    resp = chat("简单介绍人工智能")
    print(resp)