"""Hugging Face Spaces (Gradio + FastAPI) entrypoint for AdamPi backend."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("NEUROROUTE_DB_PATH", "/tmp/neuroroute.db")
os.environ.setdefault("NEUROROUTE_CACHE_PATH", "/tmp/semantic_cache.json")

try:
    import spaces  # Required when hosted on Hugging Face ZeroGPU hardware

    _gpu_decorator = spaces.GPU
except ImportError:  # Local CPU fallback outside Hugging Face Spaces
    _gpu_decorator = lambda fn: fn

import gradio as gr
import uvicorn

from backend.main import app as fastapi_app


@_gpu_decorator
def _hf_gpu_probe(text: str) -> str:
    return f"AdamPi Inference Backend Active: {text}"


with gr.Blocks(title="AdamPi API Backend") as _status_panel:
    gr.Markdown(
        "# AdamPi Adaptive Inference API\n"
        "FastAPI control plane is active at `/api/health`."
    )
    _in = gr.Textbox(value="ok", visible=False)
    _out = gr.Textbox(visible=False)
    _btn = gr.Button("Check", visible=False)
    _btn.click(fn=_hf_gpu_probe, inputs=_in, outputs=_out)

app = gr.mount_gradio_app(fastapi_app, _status_panel, path="/ui")

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "7860")),
    )
