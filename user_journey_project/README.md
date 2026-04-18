# 用户旅程图数据分析方法研究

本项目严格依据用户提供的《用户旅程图数据分析方法研究 —— 详细项目设计方案》实现，覆盖：

- 通用 CSV Schema 的用户旅程数据结构
- Python 标准库 `user_journey_analytics`
- FastAPI 后端接口
- React + TypeScript 前端
- 三类合成数据生成脚本
- 端到端分析流水线与示例输出

## 目录

```text
user_journey_project/
├── user_journey_analytics/
├── backend/
├── frontend/
├── scripts/
├── data/
├── analysis_outputs/
├── requirements.txt
└── README.md
```

## 快速开始

### 1. 安装 Python 依赖

```bash
python -m venv .venv
source .venv/bin/activate   # Windows 请改用 .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 生成三类合成数据

```bash
python scripts/generate_synthetic_data.py
```

### 3. 运行完整分析（以电商数据为例）

```bash
python scripts/run_analysis.py --input data/ecommerce_journeys.csv --dataset-name ecommerce_synthetic
```

输出将写入 `analysis_outputs/`。

### 4. 启动后端

```bash
uvicorn backend.main:app --reload
```

### 5. 启动前端

```bash
cd frontend
npm install
npm run dev
```

## 已实现内容

### Python 标准库
- `preprocessing.py`：CSV 读入、类型/约束检查、时间修复、衍生特征、会话重构、质量报告
- `statistics.py`：阶段切分、节点构造与规则分裂合并、聚类、网络分析
- `ml_llm.py`：痛点定位、LLM Prompt 构建、规则分析器、可选云端/本地接口抽象
- `postprocessing.py`：统一 JSON 输出和可选 HTML 报告
- `visualization.py`：Plotly 的 `UserJourneyPlot`

### 后端
实现了方案中的以下接口：
- `POST /api/upload`
- `GET /api/status/{job_id}`
- `GET /api/journey/{session_id}`
- `GET /api/journey/{session_id}/plot`
- `GET /api/batch/overview`
- `GET /api/batch/network`
- `GET /api/batch/clusters`

### 前端
实现页面骨架与关键组件：
- `UploadPage`
- `Dashboard`
- `JourneyDetail`
- `NetworkGraph`

## 无法完全离线封装的部分

以下内容已经按“可配置接口”实现，但由于运行环境限制，不在压缩包内预置真实密钥或超大模型权重：

1. **本地轻量 LLM（如 Qwen2.5-1.5B-Instruct）权重**
   - 已提供 `transformers` 加载接口与规则后备分析器
   - 默认使用规则分析器，避免无权重时报错
2. **云端 API（OpenAI / DeepSeek）**
   - 已预留适配器接口
   - 需要你自行提供 API Key 后启用
3. **Docker 与 GitHub 上传**
   - 方案中已标注“暂略”，本项目未额外扩展

## 说明

- 项目中所有关键逻辑均尽量贴合原始方案，不做偷工减料式缩写实现。
- 对于方案中存在开放描述的部分（如“样本量足够”“显著差异”），代码中采用了明确、可读、可配置的默认阈值。
