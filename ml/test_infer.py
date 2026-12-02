import os
import tempfile
import unittest
from types import SimpleNamespace

import torch
from PIL import Image

import infer


class FakeProcessor:
    def __init__(self):
        self.last_image_mode = None

    def __call__(self, images, return_tensors="pt"):
        self.last_image_mode = images.mode
        return {"pixel_values": torch.zeros((1, 3, 224, 224))}


class FakeModel:
    def __init__(self, logits, labels):
        self._logits = logits
        self.config = SimpleNamespace(id2label=labels)

    def __call__(self, **_inputs):
        return SimpleNamespace(logits=self._logits)


class InferTests(unittest.TestCase):
    def setUp(self):
        self.original_processor = infer.processor
        self.original_model = infer.model

    def tearDown(self):
        infer.processor = self.original_processor
        infer.model = self.original_model

    def test_classify_image_returns_top_k_predictions(self):
        fake_processor = FakeProcessor()
        fake_model = FakeModel(
            logits=torch.tensor([[1.0, 3.0, 2.0]]),
            labels={0: "cat", 1: "dog", 2: "car"},
        )

        infer.processor = fake_processor
        infer.model = fake_model

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            temp_path = tmp.name

        try:
            Image.new("RGBA", (16, 16), color=(255, 0, 0, 120)).save(temp_path)

            preds = infer.classify_image(temp_path, top_k=2)

            self.assertEqual(len(preds), 2)
            self.assertEqual(preds[0]["label"], "dog")
            self.assertEqual(preds[1]["label"], "car")
            self.assertEqual(fake_processor.last_image_mode, "RGB")
            self.assertGreater(preds[0]["score"], preds[1]["score"])
        finally:
            os.remove(temp_path)


if __name__ == "__main__":
    unittest.main()