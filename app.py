"""Hugging Face Spaces (Gradio Free CPU Tier) entrypoint wrapping AdamPi FastAPI."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("NEUROROUTE_DB_PATH", "/tmp/neuroroute.db")
os.environ.setdefault("NEUROROUTE_CACHE_PATH", "/tmp/semantic_cache.json")

import gradio as gr
import uvicorn

from backend.main import app as fastapi_app

with gr.Blocks(title="AdamPi API Backend") as _status_panel:
    gr.Markdown(
        "# AdamPi Adaptive Inference API\n"
        "Backend control plane is online. Check `/api/health` for live status."
    )

app = gr.mount_gradio_app(fastapi_app, _status_panel, path="/ui")

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "7860")),
    )
