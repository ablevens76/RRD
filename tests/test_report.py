"""Unit tests for single-file zero-CDN XSS-safe HTML forensic reports."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pattern_projector.report import generate_html_report, render_score_trace_svg
from pattern_projector.simulator import ScoreRow


class TestHTMLReport(unittest.TestCase):
    def test_zero_cdn_csp_and_inline_svgs(self) -> None:
        html_out = generate_html_report(title="Lab Bench Check #1")
        self.assertIn("<!doctype html>", html_out.lower())
        self.assertIn("Content-Security-Policy", html_out)
        self.assertIn("default-src 'none'", html_out)
        # No external scripts, stylesheets, or CDN URLs anywhere in generated HTML.
        # Only the mandatory inline SVG XML namespace URI is permitted.
        lower = html_out.lower()
        self.assertNotIn("<script", lower)
        self.assertNotIn("https://", lower)
        self.assertNotIn("<link ", lower)
        self.assertNotIn("src=\"http", lower)
        self.assertNotIn("href=\"http", lower)
        stripped_ns = lower.replace('xmlns="http://www.w3.org/2000/svg"', "")
        self.assertNotIn("http://", stripped_ns)
        self.assertGreaterEqual(html_out.count("<svg "), 4)

    def test_xss_payloads_are_escaped_everywhere(self) -> None:
        payload = '<script>alert("xss")</script><img src=x onerror=alert(1)>'
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "report.html"
            html_out = generate_html_report(
                title=payload,
                notes=[payload],
                out_path=out_file,
            )
            disk_html = out_file.read_text(encoding="utf-8")
            self.assertEqual(html_out, disk_html)
        self.assertNotIn("<script>", html_out)
        self.assertNotIn("<img src=x", html_out)
        self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", html_out)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html_out)

    def test_empty_and_single_class_rows_handled_gracefully(self) -> None:
        empty_svg = render_score_trace_svg([])
        self.assertIn("No score trace rows available", empty_svg)

        single_class = [
            ScoreRow(t=0.0, active=0, mask_index=0, score=0.9),
            ScoreRow(t=0.1, active=0, mask_index=0, score=0.8),
        ]
        html_out = generate_html_report(score_rows=single_class)
        self.assertIn("No dual-class ROC data available", html_out)
        self.assertIn("n/a", html_out)


if __name__ == "__main__":
    unittest.main()
