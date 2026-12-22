import unittest

import torch

from train import _masked_accuracy_counts


class TestMaskedAccuracyCounts(unittest.TestCase):
    def test_accuracy_counts_only_observed_labels(self) -> None:
        probabilities = torch.tensor([[0.8, 0.3], [0.2, 0.9]])
        targets = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])

        correct, observed = _masked_accuracy_counts(probabilities, targets, mask)

        self.assertEqual((correct.item(), observed.item()), (2, 3))

    def test_accuracy_counts_zero_when_no_labels_are_observed(self) -> None:
        probabilities = torch.tensor([[0.8]])
        targets = torch.tensor([[1.0]])
        mask = torch.tensor([[0.0]])

        correct, observed = _masked_accuracy_counts(probabilities, targets, mask)

        self.assertEqual((correct.item(), observed.item()), (0, 0))


if __name__ == "__main__":
    unittest.main()
