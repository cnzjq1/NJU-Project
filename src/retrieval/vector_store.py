import chromadb
from src.utils.file_io import load_config
from src.retrieval.embedding import get_text_embedding

cfg = load_config()
store_path = cfg["vector_store_path"]
top_k_dense = cfg["top_k_dense"]

client = chromadb.PersistentClient(path=store_path)
collection = client.get_or_create_collection(name="pdf_rag_collection")

def build_vector_db(chunks):
    ids = []
    embeddings = []
    documents = []
    metadatas = []
    
    for idx, chunk in enumerate(chunks):
        text = chunk["content"]
        emb = get_text_embedding(text)
        ids.append(f"chunk_{idx}")
        embeddings.append(emb.tolist())
        documents.append(text)
        metadatas.append({
            "filename": chunk["filename"],
            "page": chunk["page"],
            "section": chunk["section"],
            "chunk_idx": idx
        })
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )

def dense_retrieve (query: str):
   query_emb = get_text_embedding (query)
   res = collection.query (
   query_embeddings=[query_emb.tolist ()],
n_results=top_k_dense
)
   results = []
   for i in range(len(res["ids"][0])):
        results.append({
"content": res["documents"][0][i],
"filename": res["metadatas"][0][i]["filename"],
"page": res["metadatas"][0][i]["page"],
"section": res["metadatas"][0][i]["section"],
"score": res["distances"][0][i]
})
   return results