"""Focused tests of length fairness, selection, and grouped comparisons."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import benchmark_transformer as benchmark
except ModuleNotFoundError as error:
    if error.name not in ("torch", "transformers", "huggingface_hub", "safetensors", "tokenizers"):
        raise
    benchmark = None


@unittest.skipIf(benchmark is None, "Optional Transformer dependencies are not installed")
class TransformerBenchmarkTests(unittest.TestCase):
    def tokens(self):
        tokens = {name: list(range(count)) for name, count in (
            ("post_text", 160), ("title", 80), ("body_1000", 1500),
        )}
        offsets = {name: [(i, i + 1) for i in values] for name, values in tokens.items()}
        texts = {name: "x" * len(values) for name, values in tokens.items()}
        return tokens, offsets, texts

    def test_c_fits_512_and_matched_text_uses_exact_offsets(self):
        sequence, visible, sizes = benchmark.pack_fields(*self.tokens(), 101, 102, "C")
        self.assertEqual(len(sequence), 512)
        self.assertEqual(len(visible["post_text"]), 128)
        self.assertEqual(len(visible["title"]), 64)
        self.assertEqual(len(visible["body_1000"]), 316)
        self.assertEqual(sizes["body_1000"], {"original": 1500, "visible": 316})

    def test_short_inputs_keep_same_visible_fields_as_c(self):
        _, c, _ = benchmark.pack_fields(*self.tokens(), 101, 102, "C")
        for condition, count in (("A", 1), ("B", 2)):
            sequence, visible, _ = benchmark.pack_fields(*self.tokens(), 101, 102, condition)
            self.assertEqual(len(visible), count)
            for field, value in visible.items():
                self.assertEqual(value, c[field])
            self.assertEqual(sequence[-1], 102)

    def test_unused_prefix_budget_reaches_body_but_not_other_prefix(self):
        tokens, offsets, texts = self.tokens()
        tokens["post_text"], offsets["post_text"], texts["post_text"] = [7], [(0, 1)], "x"
        sequence, visible, _ = benchmark.pack_fields(tokens, offsets, texts, 101, 102, "C")
        self.assertEqual(len(sequence), 512)
        self.assertEqual(len(visible["title"]), 64)
        self.assertEqual(len(visible["body_1000"]), 443)

    def test_threshold_tie_keeps_first_grid_entry(self):
        chosen, grid = benchmark.choose_threshold(
            np.asarray([False, True]), np.asarray([-10, 10]),
        )
        self.assertEqual(chosen["threshold"], 0)
        self.assertEqual(len(grid), 5)

    def test_dynamic_padding_masks_only_real_tokens(self):
        loader = benchmark.make_loader(
            ["a", "b"], {"a": [101, 102], "b": [101, 7, 102]},
            {"a": False, "b": True},
        )
        batch = next(iter(loader))
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 8))
        self.assertEqual(batch["attention_mask"].sum(dim=1).tolist(), [2, 3])
        self.assertEqual(batch["labels"].tolist(), [0, 1])

    def test_mean_seed_bootstrap_identical_predictions_has_zero_difference(self):
        y = np.asarray([False, False, True, True])
        predictions = [[y.copy() for _ in range(3)] for _ in range(3)]
        result = benchmark.bootstrap_contrasts(y, ["a", "b", "c", "d"], predictions, 30)
        for contrast in result.values():
            self.assertEqual(contrast["mean_delta"], 0)
            self.assertEqual(contrast["ci95"], [0, 0])

    def test_public_result_no_overwrite_precedes_gpu_or_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileExistsError):
                benchmark.run(Path("missing"), Path(folder))


if __name__ == "__main__":
    unittest.main()
