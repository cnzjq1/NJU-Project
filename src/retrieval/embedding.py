from sentence_transformers import SentenceTransformer
from src.utils.file_io import load_config

cfg = load_config()
model_name = cfg["embedding_model"]

_emb_model = None

def get_embedding_model():
    global _emb_model
    if _emb_model is None:
        _emb_model = SentenceTransformer(model_name)
    return _emb_model

def get_text_embedding(text: str):
    model = get_embedding_model()
    return model.encode(text, normalize_embeddings=True)