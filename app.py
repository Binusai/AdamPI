"""Hugging Face Spaces (Gradio + FastAPI) entrypoint for AdamPi backend."""

from __future__ import annotations

import inspect
import os

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("NEUROROUTE_DB_PATH", "/tmp/neuroroute.db")
os.environ.setdefault("NEUROROUTE_CACHE_PATH", "/tmp/semantic_cache.json")
# Disable Gradio Node/SSR server so it does not claim port 7860 before Uvicorn binds
os.environ["GRADIO_SSR_MODE"] = "false"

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

_mount_kwargs: dict[str, object] = {"path": "/ui"}
if "ssr_mode" in inspect.signature(gr.mount_gradio_app).parameters:
    _mount_kwargs["ssr_mode"] = False

app = gr.mount_gradio_app(fastapi_app, _status_panel, **_mount_kwargs)

if __name__ == "__main__":
    target_port = int(os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT") or "7860")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=target_port,
    )
