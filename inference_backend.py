"""Shared inference helpers for BehaveAI's PyTorch, MPS, and NCNN backends."""


INFERENCE_BACKENDS = ("pytorch", "mps", "ncnn")


def resolve_inference_backend(settings):
    """Resolve the explicit backend, retaining the legacy use_ncnn setting."""
    configured = settings.get("inference_backend", "").strip().lower()
    if configured:
        if configured not in INFERENCE_BACKENDS:
            choices = ", ".join(INFERENCE_BACKENDS)
            raise ValueError(
                f"inference_backend must be one of {choices}; got {configured!r}"
            )
        return configured
    return "ncnn" if settings.get("use_ncnn", "false").lower() == "true" else "pytorch"


def inference_device(backend):
    """Return an Ultralytics device override for a resolved backend."""
    return "mps" if backend == "mps" else None


def require_backend_available(backend):
    """Fail clearly when a requested hardware backend is unavailable."""
    if backend != "mps":
        return
    import torch

    if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
        raise RuntimeError(
            "inference_backend=mps was requested, but PyTorch MPS is not available. "
            "Use an Apple-silicon PyTorch build with MPS support or select pytorch."
        )


def predict_ordered_batch(model, images, confidence, device=None):
    """Run one Ultralytics call and preserve the one-result-per-image contract."""
    if not images:
        return []
    source = images[0] if len(images) == 1 else list(images)
    options = {"conf": confidence, "verbose": False}
    if device is not None:
        options["device"] = device
    results = list(model.predict(source, **options))
    if len(results) != len(images):
        raise RuntimeError(
            f"Primary detector returned {len(results)} results for "
            f"{len(images)} input images"
        )
    return results
