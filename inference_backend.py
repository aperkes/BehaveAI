"""Shared inference helpers for ordered BehaveAI detector batches."""


def predict_ordered_batch(model, images, confidence):
    """Run one Ultralytics call and preserve the one-result-per-image contract."""
    if not images:
        return []
    source = images[0] if len(images) == 1 else list(images)
    results = list(model.predict(source, conf=confidence, verbose=False))
    if len(results) != len(images):
        raise RuntimeError(
            f"Primary detector returned {len(results)} results for "
            f"{len(images)} input images"
        )
    return results
