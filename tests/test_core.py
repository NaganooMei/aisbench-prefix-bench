"""CPU-only checks: no AISBench, no NPU, no network."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from abpb import dataset, metrics, reporting
from abpb.config import Case, ConfigError, load_config


class FakeTokenizer:
    """One character per token, printable CJK range so every id decodes."""

    vocab_size = 0x4E00

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


class DriftingTokenizer(FakeTokenizer):
    def decode(self, ids, skip_special_tokens=True):
        text = super().decode(ids, skip_special_tokens=skip_special_tokens)
        if text.startswith("xxx"):
            return text[:-1]
        if text.startswith("zz") and len(ids) >= 16:
            return ""
        return text


def write_config(tmp: str, **overrides) -> str:
    payload = {
        "services": [
            {
                "name": "svc",
                "base_url": "http://127.0.0.1:8000",
                "served_model": "m",
                "model_path": "/models/m",
            }
        ],
        "cases": [
            {
                "input_len": 1024,
                "output_len": 1,
                "hit_rate": 0.5,
                "concurrency": 4,
                "num_requests": 8,
            }
        ],
        "block_tokens": 128,
        "corpus_path": "assets/corpus.txt",
        "work_dir": "work",
        "results_dir": "results",
    }
    payload.update(overrides)
    path = os.path.join(tmp, "bench.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return path


class ConfigTests(unittest.TestCase):
    def test_pd_endpoints_and_service_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(
                tmp,
                seed_base_urls=["http://p0:8000/", "http://p1:8000"],
                health_urls=["http://proxy:8000/healthcheck"],
                metrics={"urls": ["http://p0:8000/metrics", "http://p1:8000/metrics"]},
                reset={"base_urls": ["http://p0:8000/", "http://d0:8000"]},
            )
            config = load_config(path)
            service = config.services[0]
            self.assertEqual(service.seed_base_urls, ("http://p0:8000", "http://p1:8000"))
            self.assertEqual(service.health_urls, ("http://proxy:8000/healthcheck",))
            self.assertEqual(
                service.metrics_urls,
                ("http://p0:8000/metrics", "http://p1:8000/metrics"),
            )
            self.assertEqual(service.reset_base_urls, ("http://p0:8000", "http://d0:8000"))

            with open(path, encoding="utf-8") as source:
                raw = json.load(source)
            raw["services"][0].update(
                seed_base_urls=["http://other-p:8000"],
                health_urls=["http://other-p:8000/health"],
                metrics={"url": "http://other-p:8000/metrics"},
                reset={"base_urls": ["http://other-p:8000"]},
            )
            with open(path, "w", encoding="utf-8") as target:
                json.dump(raw, target)
            service = load_config(path).services[0]
            self.assertEqual(service.seed_base_urls, ("http://other-p:8000",))
            self.assertEqual(service.health_urls, ("http://other-p:8000/health",))
            self.assertEqual(service.metrics_url, "http://other-p:8000/metrics")
            self.assertIsNone(service.metrics_urls)
            self.assertEqual(service.reset_base_urls, ("http://other-p:8000",))

    def test_invalid_pd_endpoints_are_rejected(self):
        for overrides in (
            {"seed_base_urls": []},
            {"seed_base_urls": None},
            {"seed_base_urls": ["http://p:8000", "http://p:8000/"]},
            {"seed_base_urls": ["http://p:8000?rank=0"]},
            {"health_urls": "http://p:8000/health"},
            {"health_urls": ["file:///health"]},
            {"metrics": {"url": "http://p/metrics", "urls": ["http://p/metrics"]}},
            {"metrics": {"urls": []}},
            {"metrics": {"url": "http:///metrics"}},
            {"reset": {"base_urls": ["http://p:8000#fragment"]}},
        ):
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ConfigError):
                    load_config(write_config(tmp, **overrides))

    def test_prefix_is_block_aligned(self):
        case = Case(1024, 1, 0.9, 4, 8)
        self.assertEqual(case.prefix_tokens(128), 896)
        self.assertEqual(case.suffix_tokens(128), 1024 - 896)

    def test_rejects_bad_hit_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(
                tmp,
                cases=[
                    {
                        "input_len": 1024,
                        "output_len": 1,
                        "hit_rate": 1.1,
                        "concurrency": 1,
                        "num_requests": 1,
                    }
                ],
            )
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_rejects_concurrency_above_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(
                tmp,
                cases=[
                    {
                        "input_len": 1024,
                        "output_len": 1,
                        "hit_rate": 0.5,
                        "concurrency": 8,
                        "num_requests": 4,
                    }
                ],
            )
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_unknown_mode_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(tmp, modes=["hbm", "restart"])
            with self.assertRaises(ConfigError):
                load_config(path)


class DatasetTests(unittest.TestCase):
    def test_fit_compensates_for_tokens_lost_in_round_trip(self):
        tok = DriftingTokenizer()
        fitted = dataset.fit_tokens(tok, "xxx", 16)
        self.assertEqual(len(tok.encode(fitted)), 16)

    def test_replaces_unstable_prefix_and_preserves_request_count(self):
        tok = DriftingTokenizer()
        corpus = ["zz", "beta", "gamma"]
        case = Case(32, 1, 0.5, 2, 2)
        with tempfile.TemporaryDirectory() as temp:
            history = Path(temp) / "picked.json"
            picker = dataset.PrefixPicker(corpus, history)
            built = dataset.build_dataset(tok, corpus, case, 1, seed=1, picker=picker)

            self.assertEqual(len(built.full_rows), 2)
            self.assertEqual(len(built.prefix_rows), 2)
            for prefix, prompt in zip(built.prefix_rows, built.full_rows):
                head, ids = tok.encode(prefix), tok.encode(prompt)
                self.assertEqual(len(head), 16)
                self.assertEqual(len(ids), 32)
                self.assertEqual(ids[: len(head)], head)

            self.assertEqual(json.loads(history.read_text())["picked_ids"], [1, 2])
            picker = dataset.PrefixPicker(corpus, history)
            short = dataset.build_dataset(
                tok, corpus, Case(14, 1, 0.5, 1, 1), 1, seed=1, picker=picker
            )
            self.assertEqual(short.prefix_rows, ["zzzzzzz"])

    def test_exhausted_corpus_reports_drift_without_recording_partial_choices(self):
        tok = DriftingTokenizer()
        corpus = ["zz", "beta"]
        with tempfile.TemporaryDirectory() as temp:
            history = Path(temp) / "picked.json"
            picker = dataset.PrefixPicker(corpus, history)
            with self.assertRaisesRegex(
                dataset.DatasetError,
                r"prefixes of 16 tokens, found 1\. Skipped 1.*expected 16 tokens, got 0",
            ):
                dataset.build_dataset(
                    tok, corpus, Case(32, 1, 0.5, 2, 2), 1, seed=1, picker=picker
                )
            self.assertFalse(history.exists())
            self.assertFalse(picker.used)

    def test_prefix_and_tail_shape(self):
        tok = FakeTokenizer()
        case = Case(1024, 1, 0.5, 2, 6, prefix_num=2)
        built = dataset.build_dataset(
            tok, ["abcdefghij", "klmnopqrst"], case, 128, seed=7
        )
        self.assertEqual(built.prefix_tokens, 512)
        self.assertEqual(len(built.full_rows), 6)
        # seeding sends one request per distinct prefix; the runner repeats it per DP
        self.assertEqual(len(built.prefix_rows), 2)
        for row in built.full_rows:
            self.assertGreater(len(tok.encode(row)), built.prefix_tokens)

    def test_default_is_one_prefix_per_request(self):
        tok = FakeTokenizer()
        case = Case(1024, 1, 0.5, 4, 4)
        built = dataset.build_dataset(
            tok, ["abcdefghij", "klmnopqrst", "uvwxyz", "0123456"], case, 128, seed=5
        )
        self.assertEqual(len(built.prefix_rows), 4)
        heads = {row[: built.prefix_tokens] for row in built.full_rows}
        self.assertEqual(len(heads), 4)

    def test_shared_prefixes_are_reused(self):
        tok = FakeTokenizer()
        case = Case(1024, 1, 0.5, 3, 4, prefix_num=2)
        built = dataset.build_dataset(
            tok, ["xyzw" * 30, "abcd" * 30], case, 128, seed=3
        )
        heads = {row[: built.prefix_tokens] for row in built.full_rows}
        self.assertEqual(len(heads), 2)

    def test_seed_changes_unique_tokens_and_suffix(self):
        tok = FakeTokenizer()
        case = Case(1024, 1, 0.5, 2, 2)
        first = dataset.build_dataset(
            tok, ["abcdefghij", "klmnopqrst"], case, 128, seed=1
        )
        second = dataset.build_dataset(
            tok, ["abcdefghij", "klmnopqrst"], case, 128, seed=2
        )
        self.assertNotEqual(first.full_rows, second.full_rows)

    def test_tails_are_unique(self):
        tok = FakeTokenizer()
        case = Case(512, 1, 0.5, 3, 4, prefix_num=1)
        built = dataset.build_dataset(tok, ["pqrs" * 30], case, 128, seed=11)
        tails = [row[built.prefix_tokens :] for row in built.full_rows]
        self.assertEqual(len(set(tails)), len(tails))


class MetricsTests(unittest.TestCase):
    def test_hit_summary(self):
        before = {
            metrics.HBM_QUERIES: 100.0,
            metrics.HBM_HITS: 0.0,
            metrics.EXT_QUERIES: 200.0,
            metrics.EXT_HITS: 50.0,
        }
        after = {
            metrics.HBM_QUERIES: 300.0,
            metrics.HBM_HITS: 20.0,
            metrics.EXT_QUERIES: 600.0,
            metrics.EXT_HITS: 250.0,
        }
        summary = metrics.hit_summary(before, after)
        self.assertEqual(summary["hbm_queries"], 200.0)
        self.assertAlmostEqual(summary["hbm_hit_rate"], 0.1)
        self.assertAlmostEqual(summary["external_hit_rate"], 200.0 / 200.0)
        self.assertAlmostEqual(summary["external_hit_rate_remaining"], 200.0 / 400.0)

    def test_zero_denominator_is_none(self):
        summary = metrics.hit_summary(
            {}, {metrics.EXT_QUERIES: 0.0, metrics.EXT_HITS: 0.0}
        )
        self.assertIsNone(summary["external_hit_rate"])

    def test_counter_reset_is_flagged(self):
        before = {metrics.EXT_QUERIES: 500.0, metrics.EXT_HITS: 400.0}
        after = {metrics.EXT_QUERIES: 10.0, metrics.EXT_HITS: 5.0}
        summary = metrics.hit_summary(before, after)
        self.assertTrue(summary["counter_reset"])
        self.assertIsNone(summary["external_hit_rate"])

    def test_parse_prometheus_lines(self):
        text = (
            "# HELP vllm:prefix_cache_hits_total hits\n"
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 12.0\n'
            'vllm:prefix_cache_hits_total{engine="1",model_name="m"} 8.0\n'
        )
        values: dict[str, float] = {}
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            name = line.split("{", 1)[0].split(" ", 1)[0]
            values[name] = values.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
        self.assertEqual(values["vllm:prefix_cache_hits_total"], 20.0)


class ValidationTests(unittest.TestCase):
    def test_failed_requests_rejected(self):
        from abpb import runner

        perf = {"requests_ok": 15, "requests_failed": 1}
        with self.assertRaises(Exception):
            runner._check(perf, 16, 1, "measure")

    def test_missing_counts_rejected(self):
        from abpb import runner

        with self.assertRaises(Exception):
            runner._check({"ttft": 10.0}, 16, 1, "measure")

    def test_short_output_rejected(self):
        from abpb import runner

        perf = {"requests_ok": 2, "requests_failed": 0, "output_tokens": 4}
        with self.assertRaises(Exception):
            runner._check(perf, 2, 512, "measure")


class ReportingTests(unittest.TestCase):
    def test_row_marks_missing_metrics(self):
        class Result:
            service = "svc"
            case = "in8192_out1_hit0.90_c8_n16"
            mode = "posix-reset"
            target_hit = 0.9
            perf = {"ttft": 808.3, "output_throughput": 12.5}
            hits = {"hbm_hit_rate": 0.0, "external_hit_rate": 0.984}
            status = "ok"
            error = ""

        row = reporting.row_for(Result())
        self.assertEqual(row[2], "8K")
        self.assertEqual(row[4], "0.0%")
        self.assertEqual(row[5], "98.4%")
        self.assertEqual(row[6], "n/a")  # hit tokens unavailable without counters
        self.assertEqual(row[8], "808.3")
        self.assertEqual(row[9], "n/a")


if __name__ == "__main__":
    unittest.main()
