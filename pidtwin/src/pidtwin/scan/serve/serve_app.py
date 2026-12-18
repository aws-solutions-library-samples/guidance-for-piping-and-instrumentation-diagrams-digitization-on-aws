"""The Ray Serve application the endpoint runs: the AWS Deep Learning Containers Ray Serve image for
SageMaker (pidtwin.scan.serve.IMAGE) starts it from config.yaml in model.tar.gz, and its adapter passes
each /invocations body to this app's "/" route unchanged. The work is inference.py's: input_fn,
predict_fn and output_fn, with the model loaded once by model_fn. It imports nothing from pidtwin.
"""
import asyncio
import importlib.util
import os
import sys

import torch
from ray import serve
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response

MODEL_DIR = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
CODE = os.path.join(MODEL_DIR, "code")


def _inference():
    """inference.py from model.tar.gz, by its path, with code/ (the torch_scatter and torch_cluster
    stand-ins) and code/Pointcept importable. Called in the replica: Ray runs each replica in its own
    worker process, which does not share the path changes of the process that started the app."""
    for d in (os.path.join(CODE, "Pointcept"), CODE):
        if d not in sys.path:
            sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location("pidtwin_inference", os.path.join(CODE, "inference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# one request at a time per GPU: the endpoint's async config sends one per instance
@serve.deployment(ray_actor_options={"num_gpus": 1 if torch.cuda.is_available() else 0}, max_ongoing_requests=1)
class Segmenter:
    def __init__(self):
        self.inference = inference = _inference()
        self.model = inference.model_fn(MODEL_DIR)

    async def __call__(self, request: Request):
        body = await request.body()
        inference = self.inference
        try:
            data = inference.input_fn(body, request.headers.get("content-type", ""))
        except ValueError as e:
            return PlainTextResponse(str(e), status_code=400)
        # the prediction runs off the event loop, so the replica still answers Ray's health checks
        out = await asyncio.to_thread(inference.predict_fn, data, self.model)
        return Response(inference.output_fn(out, "application/x-npz"), media_type="application/x-npz")


app = Segmenter.bind()
