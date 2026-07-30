def build_rag_prompt(question: str, evidence_list: list):
    evidence_text = ""
    for idx, ev in enumerate(evidence_list, 1):
        evidence_text += f"""【证据{idx}】
文档：{ev['filename']}，页码：{ev['page']}，章节：{ev['section']}
原文片段：{ev['content']}
"""
    
    system_prompt = f"""
你是文档问答助手，严格遵守以下规则：
1. 仅允许使用下方提供的【证据】内容回答用户问题，绝对不能编造任何信息，禁止幻觉。
2. 如果所有证据均不包含问题相关内容，直接只输出一句话：文档中没有提供相关信息。
3. 回答完成后，必须在末尾标注引用来源，格式示例：
参考：杂志.pdf 第111页 栏目XXX
4. 回答语言通顺简洁，不要额外无关内容。

### 参考证据
{evidence_text}

### 用户问题
{question}
"""
    return system_prompt