# ResearchMate AI

An AI research assistant, currently in early development.

## Status
Phase 1: LLM provider integration with fallback.

## Requirements
- Windows with PowerShell
- Python 3.12
- Git
- Gemini and Groq API keys

## Setup

Run these in PowerShell from the project folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Add your Gemini and Groq API keys to `.env`. Never commit this file.

## Usage

```powershell
python -m backend.llm.gemini_client      # test Gemini (uses quota)
python -m backend.llm.groq_client        # test Groq (uses quota)
python -m backend.llm.provider_manager   # primary with fallback (uses quota)
python -m pytest -v                      # mocked tests (no quota)
```

## Fallback behaviour

The fallback is used for timeouts, connection errors and HTTP 408, 429, 500, 502, 503 and 504. Other errors, including invalid keys, are raised. A rate-limited provider is skipped for 60 seconds while the program is running.