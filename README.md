# PDF混合检索RAG系统
## 项目简介
基于PDF文档的RAG问答系统，支持本地BGE向量/重排模型 + OpenAI兼容LLM接口，可离线构建索引、交互式问答。

## 环境依赖
```txt
pymupdf
sentence-transformers
chromadb
rank-bm25
rag_retrieval
langchain-text-splitters
openai
pyyaml
json
numpy
modelscope
```

## 目录结构 & 文件功能说明
```
project_root/
├── build_index.py          # 离线索引构建入口
├── chat_single.py          # 在线单轮问答交互入口
├── config.yaml             # 全局配置文件（所有超参/路径）
├── src/
    ├── preprocess/         # PDF解析、文本清洗、分块
    │   ├── pdf_parser.py   # PDF逐页解析，提取页面文本，识别页面最大字号作为章节section
    │   ├── text_cleaner.py # 文本清洗：去分页符、噪声行、过滤短无意义文本
    │   ├── chunk_splitter.py # 页面文本递归分块，过滤低信息量碎片块
    ├── retrieval/          # 检索、嵌入、重排、HyDE查询扩展
    │   ├── embedding.py    # BGE嵌入模型全局单例，文本向量化
    │   ├── vector_store.py # Chroma持久化向量库构建、稠密向量检索
    │   ├── bm25_retriever.py # BM25稀疏关键词检索
    │   ├── fusion_retrieval.py # HyDE四路召回 + MinMax加权+RRF混合融合 + 语义去重
    │   ├── query_expand.py # HyDE虚拟文档查询扩展模块
    │   └── rerank.py       # 两级级联重排：一级(正文+标题双维度加权打分) + LLM二级精排
    ├── generation/
    │   ├── prompt_builder.py # RAG约束Prompt构造，强制引用溯源、禁止幻觉
    │   └── llm_client.py   # OpenAI兼容LLM客户端，支持公有云/本地Qwen服务
    └── utils/
        ├── file_io.py      # yaml/json/jsonl 文件读写工具
        └── logger.py       # 全局日志（控制台+本地文件双输出）
```

## config.yaml 全字段说明
### 1. 文件路径配置
```yaml
pdf_folder: "./data"               # PDF存放根目录
pdf_files: ["handbook.pdf"]        # 需要处理的PDF文件名列表
qa_jsonl_path: "./data/qa_pairs.jsonl" # 预留问答对导出路径
vector_store_path: "./vector_store" # Chroma向量持久化目录
chunk_save_path: "./chunks_db.json" # 分块元数据存储路径（BM25加载依赖）
log_path: "./logs/run.log"         # 日志文件路径
```

### 2. PDF预处理清洗参数
```yaml
min_chunk_char_len: 80             # 低于该字符长度的块直接丢弃
remove_header_footer: true         # 是否裁剪页眉页脚（页面上下10%区域）
single_line_threshold: 40          # 单行文本少于该长度判定为噪声行丢弃
noise_patterns: [页码、版权、网址等正则] # 全局噪声文本黑名单
section_anchor_weight: true        # 分块优先保留同章节文本语义连贯
```

### 3. 分块基础参数
```yaml
chunk_size: 512
chunk_overlap: 128
split_by_section: true
```

### 4. 检索&混合融合参数
```yaml
top_k_dense: 30                    # 单轮向量检索召回数量
top_k_bm25: 30                     # 单轮BM25检索召回数量
fusion_top_n: 20                   # 融合去重后保留候选块总数
rerank_top_n: 5                    # 重排后最终送入LLM的证据数量
rrf_k: 60                          # RRF融合平滑系数
dense_weight: 0.6                  # 稠密检索归一化分数权重
bm25_weight: 0.4                   # BM25检索归一化分数权重
dedup_sim_threshold: 0.95          # 语义去重向量相似度阈值
meta_weight_bonus: 0.08            # 同时被稠密+BM25召回的块额外加分
```

### 5. HyDE查询扩展配置
```yaml
enable_hyde: true                  # 开启/关闭HyDE虚拟文档扩展
hyde_max_tokens: 384
hyde_temperature: 0.3              # 低温保证生成内容客观无幻觉
hyde_prompt: "根据问题撰写专业客观回答文本..."
```

### 6. 两级级联重排参数
```yaml
stage1_rerank_threshold: 0.05      # 一级粗排最低分数阈值，低于直接丢弃
stage1_max_candidate: 12           # 粗排后最多保留多少条进入LLM精排
stage2_mmr_rerank: true            # 是否开启LLM二级精排
mmr_lambda: 0.3
stage1_content_weight: 0.7         # 一级重排-正文相关性权重
stage1_section_weight: 0.3         # 一级重排-章节标题相关性权重
```

### 7. 本地模型路径
```yaml
embedding_model: "BGE-bge-small-zh-v1.5本地路径"
rerank_model: "BGE-bge-reranker-base本地路径"
```

### 8. LLM大模型配置
```yaml
llm_type: "api"                   
llm_temperature: 0.7
max_output_tokens: 1024
llm_api:
  api_key: "sk-xxx"
  base_url: "https://api.deepseek.com/v1"
  model_name: "deepseek-v4-flash"
```

## 使用流程
1. 修改`config.yaml`，配置PDF路径、模型本地路径、LLM api密钥；
2. 构建离线索引：`python build_index.py`；
3. 启动问答交互：`python chat_single.py`；
4. 输入问题获取带文档溯源的答案，输入`exit`退出程序。
5. 查看对话历史在保存的`rag_output.jsonl`文件

# 注意！LLM输出中有关参考的部分并不代表全部准确的输入数据，在提示中要求其输出这部分内容的目的是防止幻觉。真实rag输入需要查看jsonl文件。jsonl文件不会重复生成，多次运行chat_single的结果会依次写在rag_output.jsonl文件中，每次的问题编号从0开始。

# 注意！项目依赖的bge-small-zh-v1.5、bge-reranker-base、Qwen3.5-2B，并不在项目中，直接运行在**网络允许条件**下会下载bge-small-zh-v1.5、bge-reranker-base模型，Qwen3.5-2B模型可以通过运行build_up.py配置