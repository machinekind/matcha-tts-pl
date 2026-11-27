#!/usr/bin/env python3
"""
matcha/train.py + warm-start weights-only.

Dlaczego nie `ckpt_path=` z przerobionym checkpointem: Lightning przy ckpt_path robi strict
load_state_dict ORAZ wymaga kluczy optimizer_states/lr_schedulers (KeyError gdy ich nie ma).
Tu: model budowany z configu, potem `load_state_dict(strict=False)` z dopasowaniem kształtów –
tensory o innym rozmiarze (spk_emb.weight 109->N, encoder.emb.weight 178->179) kopiowane
w nakładającym się zakresie, reszta zostaje z inicjalizacji.

Użycie (cwd = Matcha-TTS, venv aktywny):
  MATCHA_ROOT=$(pwd) python train_matcha_warm.py experiment=polish_ms +warm_ckpt=/abs/matcha_vctk.ckpt [override...]
`ckpt_path=` nadal działa jak w oryginale (pełny resume).
"""
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
import lightning as L
import rootutils
import torch
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

MATCHA_ROOT = Path(os.environ.get("MATCHA_ROOT", os.getcwd())).resolve()
rootutils.setup_root(str(MATCHA_ROOT), indicator=".project-root", pythonpath=True)

from matcha import utils  # noqa: E402

log = utils.get_pylogger(__name__)


def warm_load(model: torch.nn.Module, ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src = ckpt.get("state_dict", ckpt)
    own = model.state_dict()
    new = {}
    copied = partial = skipped = 0
    for k, v in own.items():
        if k not in src:
            skipped += 1
            log.warning(f"[warm] brak w ckpt: {k} {tuple(v.shape)}")
            continue
        o = src[k]
        if tuple(o.shape) == tuple(v.shape):
            new[k] = o
            copied += 1
        elif o.ndim == v.ndim:
            t = v.clone()
            sl = tuple(slice(0, min(a, b)) for a, b in zip(v.shape, o.shape))
            t[sl] = o[sl]
            new[k] = t
            partial += 1
            log.info(f"[warm] częściowo: {k} {tuple(o.shape)} -> {tuple(v.shape)}")
        else:
            skipped += 1
            log.warning(f"[warm] pominięto (ndim): {k} {tuple(o.shape)} vs {tuple(v.shape)}")
    extra = sorted(set(src) - set(own))
    if extra:
        log.info(f"[warm] w ckpt, nieużyte: {extra[:10]}{' ...' if len(extra) > 10 else ''}")
    model.load_state_dict(new, strict=False)
    log.info(f"[warm] {ckpt_path}: skopiowano {copied}, częściowo {partial}, pominięto {skipped} tensorów")


@utils.task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    warm = cfg.get("warm_ckpt")
    if warm and not cfg.get("ckpt_path"):
        warm_load(model, warm)

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = utils.instantiate_callbacks(cfg.get("callbacks"))
    log.info("Instantiating loggers...")
    logger: List[Logger] = utils.instantiate_loggers(cfg.get("logger"))
    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {"cfg": cfg, "datamodule": datamodule, "model": model, "callbacks": callbacks,
                   "logger": logger, "trainer": trainer}
    if logger:
        utils.log_hyperparameters(object_dict)

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))
        # ModelCheckpoint(every_n_epochs=N) zapisuje last.ckpt tylko przy swoich wyzwoleniach – bez tego koniec fit
        # (max_steps w środku epoki) zostawia last.ckpt sprzed N epok. Jawny zapis stanu końcowego:
        final = Path(trainer.default_root_dir) / "checkpoints" / "final.ckpt"
        final.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(final))
        log.info(f"Zapisano stan końcowy: {final} (global_step={trainer.global_step})")

    return dict(trainer.callback_metrics), object_dict


@hydra.main(version_base="1.3", config_path=str(MATCHA_ROOT / "configs"), config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    utils.extras(cfg)
    metric_dict, _ = train(cfg)
    return utils.get_metric_value(metric_dict=metric_dict, metric_name=cfg.get("optimized_metric"))


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
