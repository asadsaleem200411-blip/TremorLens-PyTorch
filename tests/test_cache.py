
import time
import unittest

from src.cache import PredictionCache


class TestPredictionCache(unittest.TestCase):

    def test_cache_miss_and_hit(self):
        cache = PredictionCache()
        key = ("a", "b", "c", "ml")

        found, value = cache.get(key)
        self.assertFalse(found)
        self.assertIsNone(value)

        cache.set(key, 25.5)
        found, value = cache.get(key)

        self.assertTrue(found)
        self.assertEqual(value, 25.5)
        self.assertEqual(cache.stats()["hits"], 1)
        self.assertEqual(cache.stats()["misses"], 1)

    def test_lru_eviction(self):
        cache = PredictionCache(max_entries=2)

        cache.set("first", 1)
        cache.set("second", 2)
        cache.get("first")
        cache.set("third", 3)

        self.assertFalse(cache.get("second")[0])
        self.assertTrue(cache.get("first")[0])
        self.assertTrue(cache.get("third")[0])
        self.assertEqual(cache.stats()["evictions"], 1)

    def test_ttl_expiration(self):
        cache = PredictionCache(ttl_seconds=0.05)
        cache.set("key", 10)

        time.sleep(0.08)

        found, value = cache.get("key")
        self.assertFalse(found)
        self.assertIsNone(value)
        self.assertEqual(cache.stats()["expirations"], 1)

    def test_clear_cache(self):
        cache = PredictionCache()
        cache.set("one", 1)
        cache.set("two", 2)

        removed = cache.clear()

        self.assertEqual(removed, 2)
        self.assertEqual(cache.stats()["entries"], 0)

    def test_cache_key_preserves_category_case(self):
        first = PredictionCache.make_key(30, 60, 4.5, "ML")
        second = PredictionCache.make_key(30, 60, 4.5, "ml")

        self.assertNotEqual(first, second)

    def test_non_finite_cache_input(self):
        with self.assertRaises(ValueError):
            PredictionCache.make_key(float("nan"), 60, 4.5, "ml")

    def test_invalid_cache_configuration(self):
        invalid_configs = [
            {"max_entries": 0},
            {"max_entries": 1.5},
            {"max_entries": True},
            {"ttl_seconds": 0},
            {"ttl_seconds": float("nan")},
            {"ttl_seconds": float("inf")},
        ]

        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    PredictionCache(**config)

    def test_expired_entries_removed_during_set(self):
        cache = PredictionCache(max_entries=2, ttl_seconds=0.05)

        cache.set("old", 1)
        time.sleep(0.08)

        cache.set("new", 2)

        self.assertTrue(cache.get("new")[0])
        self.assertEqual(cache.stats()["entries"], 1)
        self.assertEqual(cache.stats()["expirations"], 1)

    def test_stats_removes_expired_entries(self):
        cache = PredictionCache(ttl_seconds=0.05)

        cache.set("key", 10)
        time.sleep(0.08)

        stats = cache.stats()

        self.assertEqual(stats["entries"], 0)
        self.assertEqual(stats["expirations"], 1)

    def test_empty_magnitude_type_rejected(self):
        with self.assertRaises(ValueError):
            PredictionCache.make_key(30, 60, 4.5, "  ")


if __name__ == "__main__":
    unittest.main()
