import re
from src.utils.file_io import load_config

cfg = load_config()
NOISE_PATTERNS = cfg.get("noise_patterns", [])
SINGLE_LINE_THRESH = cfg.get("single_line_threshold", 40)

def clean_text(text: str) -> str:
    text = re.sub(r"\n+", "\n", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\f", "", text)  # 分页符
    
    lines = text.split("\n")
    valid_lines = []
    for line in lines:
        line_strip = line.strip()
        if not line_strip:
            continue
        is_noise = False
        for pat in NOISE_PATTERNS:
            if re.match(pat, line_strip):
                is_noise = True
                break
        if is_noise:
            continue
        # 过滤极短无意义单行（页眉页脚短标语）
        if len(line_strip) < SINGLE_LINE_THRESH and re.fullmatch(r"[\u4e00-\u9fa5a-zA-Z0-9]+", line_strip):
            continue
        valid_lines.append(line_strip)
    
    clean_body = "\n".join(valid_lines)
    return clean_body.strip()

def filter_low_info_block(chunk_text: str) -> bool:
    min_len = cfg.get("min_chunk_char_len", 80)
    if len(chunk_text) < min_len:
        return True
    # 纯数字/符号占比过高判定无信息
    digit_count = len(re.findall(r"\d", chunk_text))
    total = len(chunk_text)
    if total > 0 and digit_count / total > 0.7:
        return True
    return False