# ScholarZoom

Zoom into your research. Upload research papers, ask questions, and check every answer against the page it came from.

![ScholarZoom answering a question with a source card open](docs/screenshot.png)

## Features

- Answers with file and page citations, and the excerpt behind each one
- Local embeddings with FAISS vector search
- Token-based chunking, so the embedding model reads each chunk in full
- Overview mode for broad questions such as "Summarize both papers"
- Fallback between Gemini and Groq

## How it works

    PDF -> pages -> token-sized chunks -> embeddings -> FAISS
    question -> matching chunks and the ones that follow -> LLM -> cited answer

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
streamlit run app.py             # start the app
python -m pytest -q              # mocked tests (no quota)
python -m llm.gemini_client      # test Gemini (uses quota)
python -m llm.groq_client        # test Groq (uses quota)
python -m llm.provider_manager   # primary with fallback (uses quota)
```

## Fallback behaviour

The fallback is used for timeouts, connection errors and HTTP 408, 429, 500, 502, 503 and 504. Other errors, including invalid keys, are raised. A rate-limited provider is skipped for 60 seconds while the program is running.

## Problems found and fixed

| Problem | Fix |
|---|---|
| 28 of 750 character-based chunks were cut off by the embedding model | Split by token count |
| Broad questions were answered with "not found" | Sample each paper instead of searching |
| A sentence split across two pages was only half retrieved | Also send the following chunk |

## Limitations

- A valid citation does not prove a claim is correct. Check the source.
- Overview mode reads samples of each paper, not the whole text.
- Overview mode is triggered by certain phrases only.
- The index is held in memory and is lost when the app stops.
- Retrieved excerpts are sent to Gemini or Groq, so don't upload private documents.