import unittest

import numpy as np

from inference_backend import (
    inference_device,
    predict_ordered_batch,
    resolve_inference_backend,
)


class FakeModel:
    def __init__(self, drop_last=False):
        self.calls = []
        self.drop_last = drop_last

    def predict(self, source, **options):
        images = source if isinstance(source, list) else [source]
        self.calls.append((images, options))
        results = [int(image[0, 0, 0]) for image in images]
        return results[:-1] if self.drop_last else results


class OrderedBatchTests(unittest.TestCase):
    def test_batch_preserves_order_and_options(self):
        images = [np.full((2, 2, 3), value, dtype=np.uint8) for value in range(4)]
        model = FakeModel()

        self.assertEqual(predict_ordered_batch(model, images, 0.55), [0, 1, 2, 3])
        self.assertEqual(len(model.calls), 1)
        _, options = model.calls[0]
        self.assertEqual(options, {"conf": 0.55, "verbose": False})

    def test_single_image_uses_same_contract(self):
        image = np.full((2, 2, 3), 7, dtype=np.uint8)
        model = FakeModel()

        self.assertEqual(predict_ordered_batch(model, [image], 0.5), [7])
        self.assertIs(model.calls[0][0][0], image)

    def test_empty_batch_skips_model(self):
        model = FakeModel()

        self.assertEqual(predict_ordered_batch(model, [], 0.5), [])
        self.assertEqual(model.calls, [])

    def test_result_count_mismatch_is_rejected(self):
        images = [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(2)]

        with self.assertRaisesRegex(RuntimeError, "1 results for 2 input images"):
            predict_ordered_batch(FakeModel(drop_last=True), images, 0.5)

    def test_mps_device_is_forwarded(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        model = FakeModel()

        predict_ordered_batch(model, [image], 0.5, device="mps")

        self.assertEqual(model.calls[0][1]["device"], "mps")


class BackendResolutionTests(unittest.TestCase):
    def test_explicit_backend_wins_over_legacy_ncnn(self):
        settings = {"inference_backend": "mps", "use_ncnn": "true"}

        self.assertEqual(resolve_inference_backend(settings), "mps")
        self.assertEqual(inference_device("mps"), "mps")

    def test_legacy_ncnn_remains_supported(self):
        self.assertEqual(resolve_inference_backend({"use_ncnn": "true"}), "ncnn")
        self.assertEqual(resolve_inference_backend({"use_ncnn": "false"}), "pytorch")

    def test_invalid_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "inference_backend must be one of"):
            resolve_inference_backend({"inference_backend": "metal"})


if __name__ == "__main__":
    unittest.main()
