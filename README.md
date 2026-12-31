# LLM Manager

A Python application for registering, configuring, and chatting with simulated language models.

## Setup

```bash
uv sync
```

## Run

Terminal interface:

```bash
uv run llm-manager
```

Gradio interface:

```bash
uv run llm-manager-ui
```

Development entry points can also be started directly:

```bash
uv run python -m llm_manager.cli
uv run python -m llm_manager.gradio_app
```

## Test

```bash
uv run pytest
```
