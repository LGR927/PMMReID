import unittest

import torch

from data.datasets.make_dataloader import build_query_gallery_missing_masks


class TestSamplewiseMissingProtocol(unittest.TestCase):
    def test_query_and_gallery_ratios_are_independent_and_deterministic(self):
        query_masks, gallery_masks = build_query_gallery_missing_masks(
            num_query=100,
            num_gallery=200,
            query_ratio=0.25,
            gallery_ratio=0.50,
            pattern='random',
            seed=7,
        )
        repeated_query, repeated_gallery = build_query_gallery_missing_masks(
            num_query=100,
            num_gallery=200,
            query_ratio=0.25,
            gallery_ratio=0.50,
            pattern='random',
            seed=7,
        )

        self.assertEqual(query_masks.shape, (100, 3))
        self.assertEqual(gallery_masks.shape, (200, 3))
        self.assertEqual(int((query_masks.sum(dim=1) < 3).sum()), 25)
        self.assertEqual(int((gallery_masks.sum(dim=1) < 3).sum()), 100)
        self.assertTrue(torch.all(query_masks.sum(dim=1) >= 1))
        self.assertTrue(torch.all(gallery_masks.sum(dim=1) >= 1))
        self.assertTrue(torch.equal(query_masks, repeated_query))
        self.assertTrue(torch.equal(gallery_masks, repeated_gallery))


if __name__ == '__main__':
    unittest.main()
