"""xCEBRA training path — regularized multi-objective contrastive solver.

This is the explainable counterpart to :mod:`model.Cebra`. Where ``Cebra.py``
uses the high-level sklearn-style ``CEBRA`` estimator (which does **not** expose
the Jacobian regulariser), xCEBRA (Schneider et al., AISTATS 2025) trains with
the multi-objective contrastive solver plus a Jacobian regulariser so that the
learned encoder admits **attribution maps with identifiability guarantees**
(see :mod:`explain.attribution`).

Two contrastive objectives are configured, mirroring the official RatInABox demo
but adapted to discrete sleep stages:

* **Stage objective** on a sub-slice of the embedding — the integer stage label
  is passed as a 1-D *continuous* variable and sampled with a ``time_delta``
  distribution (the multi-objective loader has no discrete distribution; this is
  the contrastive analogue of supervised staging).
* **Time objective** on the full embedding — a ``time`` distribution for
  temporal consistency.

Input contract matches the rest of the pipeline: ``X`` is ``(N, C, T)`` and is
flattened to ``(N, C*T)`` then reshaped to ``(N, C*T, 1)`` (``offset1-model``
expects a length-1 receptive field). ``num_neurons = C*T`` is the interpretable
input dimension that attribution maps are computed over.

NOTE: the ``time`` objective treats the concatenated epoch sequence as one
timeline, so positive pairs may bridge subject boundaries. With ``time_offset``
small relative to per-subject epoch counts this is negligible; set
``time_offset = 0`` (disables the time objective) if strict per-subject time is
required.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from ..utils import get_logger

logger = get_logger(__name__)


DEFAULT_XCEBRA_CONFIG: Dict[str, Any] = {
    "model_architecture": "offset1-model",
    "num_units": 128,
    "output_dimension": 11,
    # Embedding sub-slice driven by the stage objective; the rest is shaped by
    # the time objective. (start, end) into the output_dimension axis.
    "stage_slice": (0, 6),
    "time_slice": (0, 11),
    "time_offset": 10,
    "stage_time_delta": 1,
    "temperature": 1.0,
    "batch_size": 512,
    "learning_rate": 3e-4,
    "num_steps": 6000,
    # Jacobian-regulariser ramp (fractions of num_steps): off -> ramp on -> hold.
    "reg_start_weight": 0.0,
    "reg_end_weight": 0.1,
    "reg_on_frac": 0.25,
    "reg_off_frac": 0.5,
    "device": "cuda_if_available",
    "verbose": True,
}


def _flatten(X: np.ndarray) -> np.ndarray:
    """(N, C, T) -> (N, C*T) float32 contiguous (same contract as Cebra._flatten)."""
    if X.ndim == 3:
        X = X.reshape(X.shape[0], -1)
    return np.ascontiguousarray(X, dtype=np.float32)


def _resolve_device(device: str) -> str:
    import torch

    if device == "cuda_if_available":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _neural_tensor(X: np.ndarray, device: str):
    """(N, C, T) -> float tensor (N, C*T, 1) on ``device`` for offset1-model."""
    import torch

    Xf = _flatten(X)
    t = torch.from_numpy(Xf).float().unsqueeze(-1)  # (N, F, 1)
    return t.to(device)


def train_xcebra(config: Dict[str, Any] | None, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Build and fit an xCEBRA solver on flattened epochs ``X`` with stage labels ``y``.

    Returns a *bundle* dict carrying everything downstream stages need:
    ``solver`` (for embedding), ``model`` (the torch encoder, for attribution),
    ``output_dimension``, ``input_dim``, ``device`` and the resolved ``config``.
    """
    import torch
    import cebra.data
    import cebra.models
    import cebra.solver
    from cebra.models.jacobian_regularizer import JacobianReg
    from cebra.solver.schedulers import LinearRampUp

    cfg = {**DEFAULT_XCEBRA_CONFIG, **(config or {})}
    device = _resolve_device(cfg["device"])
    out_dim = int(cfg["output_dimension"])
    num_steps = int(cfg["num_steps"])

    Xf = _flatten(X)
    input_dim = Xf.shape[1]
    logger.info("[xcebra] building solver: input_dim=%d output_dim=%d device=%s",
                input_dim, out_dim, device)

    neural = torch.from_numpy(Xf).float().unsqueeze(-1).to(device)   # (N, F, 1)
    stage = torch.from_numpy(np.asarray(y).astype(np.float32)[:, None]).to(device)  # (N, 1)

    data = cebra.data.DatasetxCEBRA(neural, stage=stage).to(device)
    loader = cebra.data.ContrastiveMultiObjectiveLoader(
        dataset=data,
        num_steps=num_steps,
        batch_size=int(cfg["batch_size"]),
    ).to(device)

    mo = cebra.solver.MultiObjectiveConfig(loader)
    # Track how many objectives we actually push: the regularizer scheduler's
    # n_splits must equal this, else solver.step() asserts
    # len(weights_regularizer) == len(losses).
    n_objectives = 0
    # --- stage objective (label-conditioned) -------------------------------
    s0, s1 = cfg["stage_slice"]
    mo.set_slice(int(s0), int(s1))
    mo.set_loss("FixedCosineInfoNCE", temperature=float(cfg["temperature"]))
    mo.set_distribution("time_delta", time_delta=int(cfg["stage_time_delta"]),
                        label_name="stage")
    mo.push()
    n_objectives += 1
    # --- time objective (temporal consistency) -----------------------------
    if int(cfg["time_offset"]) > 0:
        t0, t1 = cfg["time_slice"]
        mo.set_slice(int(t0), int(t1))
        mo.set_loss("FixedCosineInfoNCE", temperature=float(cfg["temperature"]))
        mo.set_distribution("time", time_offset=int(cfg["time_offset"]))
        mo.push()
        n_objectives += 1
    mo.finalize()

    model = cebra.models.init(
        name=cfg["model_architecture"],
        num_neurons=input_dim,
        num_units=int(cfg["num_units"]),
        num_output=out_dim,
    ).to(device)

    regularizer = JacobianReg()
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(mo.criterion.parameters()),
        lr=float(cfg["learning_rate"]),
    )
    solver = cebra.solver.init(
        name="multiobjective-solver",
        model=model,
        feature_ranges=mo.feature_ranges,
        regularizer=regularizer,
        renormalize=True,
        criterion=mo.criterion,
        optimizer=optimizer,
        tqdm_on=bool(cfg.get("verbose", True)),
    ).to(device)

    scheduler = LinearRampUp(
        n_splits=n_objectives,
        step_to_switch_on_reg=int(num_steps * float(cfg["reg_on_frac"])),
        step_to_switch_off_reg=int(num_steps * float(cfg["reg_off_frac"])),
        start_weight=float(cfg["reg_start_weight"]),
        end_weight=float(cfg["reg_end_weight"]),
    )

    logger.info("[xcebra] fitting for %d steps (reg ramp %.3f->%.3f over [%d,%d])",
                num_steps, cfg["reg_start_weight"], cfg["reg_end_weight"],
                int(num_steps * float(cfg["reg_on_frac"])),
                int(num_steps * float(cfg["reg_off_frac"])))
    solver.fit(loader=loader, scheduler_regularizer=scheduler)
    logger.info("[xcebra] fit complete")

    return {
        "solver": solver,
        "model": model,
        "output_dimension": out_dim,
        "input_dim": input_dim,
        "device": device,
        "config": cfg,
    }


def embed_xcebra(bundle: Dict[str, Any], X: np.ndarray,
                 batch_size: int = 4096) -> np.ndarray:
    """Project epochs into the (renormalised) full xCEBRA embedding.

    ``solver.transform`` returns one embedding per *feature range*; we select the
    element whose width equals ``output_dimension`` (the full embedding), so the
    output obeys the same ``(N, output_dimension)`` contract the classifier and
    visualisation code already expect from :func:`model.Cebra.embed`.
    """
    import torch

    solver = bundle["solver"]
    out_dim = bundle["output_dimension"]
    inp = _neural_tensor(X, bundle["device"])
    # The multiobjective model defaults to ``split_outputs=True``, returning a
    # *tuple* of per-feature-range embeddings. That breaks cebra's batched
    # transform path (``torch.cat`` over a list of tuples) which triggers on
    # large inputs (N > batch_size*2). Toggle it off so the model returns the
    # full renormalised ``(N, output_dimension)`` tensor directly — same trick
    # cebra uses internally in ``_compute_metrics``.
    split_model = solver.model
    prev_split = getattr(split_model, "split_outputs", None)
    try:
        if prev_split is not None:
            split_model.set_split_outputs(False)
        with torch.no_grad():
            out = solver.transform(inp, batch_size=batch_size)
    finally:
        if prev_split is not None:
            split_model.set_split_outputs(prev_split)
    if isinstance(out, (tuple, list)):
        full = next((e for e in out if e.shape[-1] == out_dim), out[-1])
    else:
        full = out
    emb = full.detach().cpu().numpy()
    logger.info("[xcebra] embedded %s -> %s", X.shape, emb.shape)
    return np.asarray(emb)


def attribution_input(bundle: Dict[str, Any], X: np.ndarray):
    """Return the ``(N, input_dim, 1)`` tensor (grad-enabled) used for attribution."""
    return _neural_tensor(X, bundle["device"]).detach().requires_grad_(True)


def save_xcebra(bundle: Dict[str, Any], path: str) -> None:
    """Persist the trained encoder weights + config (sufficient to re-attribute)."""
    import torch

    torch.save(
        {
            "model_state_dict": bundle["model"].state_dict(),
            "config": bundle["config"],
            "input_dim": bundle["input_dim"],
            "output_dimension": bundle["output_dimension"],
        },
        path,
    )
    logger.info("[xcebra] saved encoder + config to %s", path)


def load_xcebra(path: str) -> Dict[str, Any]:
    """Rebuild the encoder from a checkpoint written by :func:`save_xcebra`.

    Returns a partial bundle (``model``, ``input_dim``, ``output_dimension``,
    ``device``, ``config``) — enough for attribution. Embedding via
    ``solver.transform`` requires a live training run; re-train for that.
    """
    import torch
    import cebra.models

    # weights_only=False: the checkpoint also stores the config dict (not tensors).
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    device = _resolve_device(cfg["device"])
    model = cebra.models.init(
        name=cfg["model_architecture"],
        num_neurons=int(ckpt["input_dim"]),
        num_units=int(cfg["num_units"]),
        num_output=int(ckpt["output_dimension"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info("[xcebra] loaded encoder from %s", path)
    return {
        "model": model,
        "input_dim": int(ckpt["input_dim"]),
        "output_dimension": int(ckpt["output_dimension"]),
        "device": device,
        "config": cfg,
    }
