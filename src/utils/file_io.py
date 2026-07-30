import json
import jsonlines
import yaml
from pathlib import Path
from src.utils.logger import logger

def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def save_json(obj, save_path):
    p = Path(save_path)
    p.parent.mkdir(exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    logger.info(f"保存JSON至 {save_path}")

def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def read_jsonl(file_path):
    data = []
    with jsonlines.open(file_path, "r") as reader:
        for line in reader:
            data.append(line)
    return data

def write_jsonl(file_path, data_list):
    p = Path(file_path)
    p.parent.mkdir(exist_ok=True)
    with jsonlines.open(p, "w") as writer:
        writer.write_all(data_list)
    logger.info(f"导出jsonl结果至 {file_path}")