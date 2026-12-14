# Span-level hallucination detection in RAG

Install dependencies:

```powershell
uv sync
```

Run:
```powershell
uv run python nlp_project.py
```

Arguments:
- `-test` uses a small train and test set
- `-small` uses a smaller model

Generate summaries and loss plot from existing results:

```powershell
uv run python results.py
```
