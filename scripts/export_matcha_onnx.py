#!/usr/bin/env python3
"""
Wrapper na matcha.onnx.export: legacy eksporter (dynamo=False) + torch.load(weights_only=False).
torch>=2.9 domyślnie używa eksportera dynamo, który nie trawi zmonkeypatchowanego forward
z pętlą ODE + dynamic_axes. Argumenty identyczne jak `python -m matcha.onnx.export`.
"""
import inspect
import sys

import torch

_orig_export = torch.onnx.export
if "dynamo" in inspect.signature(_orig_export).parameters:

    def _export(*a, **kw):
        kw.setdefault("dynamo", False)
        return _orig_export(*a, **kw)

    torch.onnx.export = _export

# torch>=2.6: torch.load domyślnie weights_only=True, a hparams w checkpointach Matcha zawierają omegaconf.DictConfig
# -> UnpicklingError. Nasze własne checkpointy, więc wymuszamy weights_only=False (Lightning przekazuje je jawnie,
# dlatego nadpisanie, nie setdefault).
_orig_load = torch.load


def _load(*a, **kw):
    kw["weights_only"] = False
    return _orig_load(*a, **kw)


torch.load = _load

from matcha.onnx.export import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
