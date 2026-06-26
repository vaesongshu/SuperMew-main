# SuperMew — 基于 Multi-Agent 协作的智能 RAG 知识库问答系统

## 项目简介

SuperMew 是一个基于大语言模型的智能问答系统。用户上传 PDF/Word/Excel 文档后，系统自动完成向量化索引，随后可通过自然语言提问，获得基于知识库内容的精准回答。

相比传统单 Agent 问答系统，本项目实现了 **LangGraph 驱动的 Multi-Agent 协作架构**：Supervisor Agent 分析用户意图并路由到专业 Agent（RAG Agent / Weather Agent / General Agent），Agent 间支持冲突检测与协作（RAG Agent 发现文档冲突时自动触发 Verification Agent 进行事实核查）。

## 核心技术亮点

### 1. Multi-Agent 协作架构
- 基于 **LangGraph StateGraph** 实现 Supervisor 路由 + 4 个专业 Agent
- **Supervisor Agent**：分析用户意图，智能路由到合适的专业 Agent
- **RAG Agent**：负责知识库检索，内置 Step-back 退步抽象 + HyDE 假设性文档生成
- **Verification Agent**：协作 Agent，当 RAG Agent 检测到文档冲突时自动触发
- **Weather Agent** / **General Agent**：分别处理天气查询与通用对话

### 2. 混合检索 RAG（Hybrid Search）
- **向量检索**：`BAAI/bge-m3` 本地嵌入（1024 维）
- **关键词检索**：Milvus 2.5+ 原生 BM25（中文分词器，服务端自动提取）
- **RRF 融合**：Reciprocal Rank Fusion (k=60) 无参数化合并双路召回
- **Jina Rerank 精排**：召回后 API 级语义重排，支持前端可视化展示排序分数
- **自适应查询重写**：检索质量不足时自动触发 Step-back 退步扩展或 HyDE 假设性文档检索

### 3. 流式交互与可视化
- **SSE 流式输出**：基于 Server-Sent Events 的逐 token 打字机效果
- **实时 Agent 调度展示**：前端实时显示 Supervisor 决策过程和各 Agent 执行步骤
- **RAG 过程可观测**：检索、评分、重写全过程在前端思考气泡中可视化

### 4. 工程化全栈
- **后端**：FastAPI + LangChain/LangGraph + Milvus + PostgreSQL + Redis
- **前端**：Vue 3 + TypeScript + Pinia + Vite，组件化架构
- **基础设施**：Docker Compose 一键部署，JWT 认证 + RBAC 权限控制
- **流式终止**：支持用户随时中断生成，前端 AbortController + 后端显式 Task 取消

---

## 系统架构

```
用户浏览器 (Vue 3 + TS)
       │  SSE / REST
       ▼
┌──────────────────────────────┐
│        FastAPI 后端           │
│  ┌──────────────────────────┐│
│  │   Multi-Agent Graph      ││
│  │   ┌─────────────────┐    ││
│  │   │  Supervisor     │    ││
│  │   └───┬───┬───┬─────┘    ││
│  │   ┌───┘   │   └──────┐   ││
│  │   ▼       ▼          ▼   ││
│  │ RAG    Weather   General ││
│  │ Agent  Agent     Agent   ││
│  │  │                       ││
│  │  ▼ (冲突时)              ││
│  │ Verification Agent       ││
│  └──────────────────────────┘│
│  ┌──────────────────────────┐│
│  │  RAG Pipeline            ││
│  │  Hybrid Search → Rerank  ││
│  │  → Grade → Rewrite       ││
│  └──────────────────────────┘│
└──────┬───────────────────────┘
       │
  ┌────┴────┬──────────┬──────────┐
  │ Milvus  │PostgreSQL│  Redis   │
  │向量数据库│ 会话存储  │  缓存    │
  └─────────┘──────────┘──────────┘
```

## RAG 检索流程

```
用户查询
  │
  ▼
Hybrid Search (向量检索 BGE-M3 + 关键词检索 BM25, RRF k=60)
  │
  ▼
Jina Rerank 语义精排 → Top-5
  │
  ▼
LLM 评分 (Yes/No)
  ├── Yes → 生成回答
  └── No  → 智能重写路由
              ├── Step-back（退步抽象）
              ├── HyDE（假设性文档生成）
              └── 二次检索 → 生成回答
```

## 技术栈

| 层级 | 技术 |
|------|------|
| **LLM 框架** | LangChain + LangGraph |
| **Web 框架** | FastAPI + Uvicorn |
| **向量数据库** | Milvus 2.5+（HNSW + 原生 BM25） |
| **向量嵌入** | BAAI/bge-m3（HuggingFace 本地推理） |
| **精排** | Jina Rerank API |
| **关系数据库** | PostgreSQL 15（SQLAlchemy ORM） |
| **缓存** | Redis 7 |
| **前端** | Vue 3 + TypeScript + Vite + Pinia |
| **容器化** | Docker Compose |

## 本地运行

### 1) 环境准备
- Python 3.12+
- Docker / Docker Compose
- Node.js（前端编译）

### 2) 启动基础设施
```bash
cp .env.example .env   # 编辑 API Key 等配置
docker compose up -d    # 启动 PostgreSQL + Redis + Milvus
```

### 3) 安装依赖 & 编译前端
```bash
# 后端
uv sync

# 前端
cd frontend && npm install && npm run build && cd ..
```

### 4) 启动应用
```bash
uv run uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```
浏览器访问 `http://127.0.0.1:8000/`

## 项目结构

```
SuperMew-main/
├── backend/
│   ├── agents/          # Multi-Agent 层（Supervisor + 4 个专业 Agent）
│   │   ├── supervisor.py
│   │   ├── rag_agent.py
│   │   ├── weather_agent.py
│   │   ├── general_agent.py
│   │   ├── verification_agent.py
│   │   └── multi_agent_graph.py
│   ├── rag/             # RAG 流水线（检索→评分→重写）
│   ├── indexing/        # 文档加载、向量化、Milvus 访问
│   ├── chat/            # 聊天服务（流式/非流式）
│   ├── api/             # HTTP 路由层
│   ├── infra/           # 基础设施（认证、数据库、缓存）
│   ├── db/              # ORM 模型
│   ├── schemas/         # Pydantic 请求/响应模型
│   └── tools/           # LangChain 工具（天气、知识库检索）
├── frontend/            # Vue 3 + TypeScript 前端
│   └── src/
│       ├── components/  # UI 组件
│       ├── stores/      # Pinia 状态管理
│       └── utils/       # 工具函数（SSE 解析等）
└── docker-compose.yml   # 基础设施编排
```

## API 速览

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/auth/register` | 用户注册 |
| POST | `/auth/login` | 登录获取 Token |
| POST | `/chat/stream` | 流式对话（SSE） |
| GET  | `/sessions` | 会话列表 |
| POST | `/documents/upload` | 上传文档（管理员） |
| DELETE | `/documents/{filename}` | 删除文档（管理员） |

---

*项目持续迭代中，欢迎 Star ⭐*
