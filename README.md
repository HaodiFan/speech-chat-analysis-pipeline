# speech-chat-analysis-pipeline

## One-line Value | 一句话价值
Turn raw speech or transcript into structured summary and Q&A-ready insights.
将原始语音/转写文本自动加工为结构化摘要与可追问洞察。

## Before / After
Before:
- Transcript cleanup and summarization depended on manual analysis.
- Follow-up Q&A lacked consistent context and reusable memory.

After:
- Backend APIs provide ASR, transcript analysis, and multi-round Q&A in one flow.
- Batch-based context is retained for iterative questioning.

## How It Works | 细节
1. `backend.py` exposes endpoints: `/get_asr_result`, `/analyze_chitchat`, `/multiple_run_chat`.
2. `main.py` orchestrates ASR, transcript post-processing, summarization, and QA.
3. LLM helpers and prompt modules produce structured analysis results.
4. Batch IDs map transcript context for follow-up interactions.

## Tech Stack
- Python, Flask
- ASR + LLM summarization pipeline
- YAML-based module configuration

## Quick Start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp configs/backend_configs.yaml.demo configs/backend_configs.yaml
cp configs/llm_configs.yaml.demo configs/llm_configs.yaml
cp configs/configs.yaml.demo configs/configs.yaml
cp configs/db_config.yaml.demo configs/db_config.yaml
python backend.py
```

## Scope & Limitations
- This is a public showcase snapshot, not a production deployment package.
- External model services and credentials must be configured by yourself.

## Portfolio Note
Prepared for portfolio reference. Sensitive runtime values are removed.
Non-commercial use only under CC BY-NC 4.0.

## License
CC BY-NC 4.0: https://creativecommons.org/licenses/by-nc/4.0/
