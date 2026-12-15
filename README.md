# The Missing AI Manual

Hands-on companion code for a series of articles on LLM internals: what happens inside
inference, decoding, retrieval and fine-tuning, and what each technique actually costs.

Every topic has its own folder with notebooks you can run on a single consumer GPU.
Numbers are labelled either **calculated** (from published model configs) or **measured**
(on the test machine listed in each folder).

| Topic | Folder | Status |
|-------|--------|--------|
| KV cache | [kv-cache/](kv-cache/) | in progress |

## Setup (Windows)

```powershell
.\scripts\setup.ps1                     # pinned llama.cpp build + test model
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\jupyter lab
```

Model files and binaries are not committed; `setup.ps1` downloads the exact versions used.
