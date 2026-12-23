"""Phase 5 Unit & Integration Tests: Local Read-Only STDIO MCP Server."""

from __future__ import annotations

import asyncio
import json
import sys
import unittest

from trace_pcr_modeling.cohort_mcp_server import (
    get_cohort_dictionary_impl,
    list_cohorts_impl,
    validate_features_against_dictionary_impl,
)


class TestPhase5MCPServer(unittest.TestCase):
    def test_mcp_read_only_catalog_functions(self) -> None:
        catalog = json.loads(list_cohorts_impl())
        self.assertEqual(catalog["server_mode"], "read_only_local_stdio")
        self.assertGreaterEqual(catalog["cohort_count"], 4)

        gse = json.loads(get_cohort_dictionary_impl("SYNTH_GSE20271"))
        self.assertTrue(gse["found"])
        self.assertEqual(gse["cohort"]["recommended_split"], "held_out_test")

        valid_check = json.loads(
            validate_features_against_dictionary_impl(["er_status", "pr_status", "gene_mki67"])
        )
        self.assertTrue(valid_check["all_valid"])
        self.assertEqual(valid_check["forbidden_features"], [])

        leak_check = json.loads(
            validate_features_against_dictionary_impl(
                ["er_status", "post_treatment_residual_tumor"]
            )
        )
        self.assertFalse(leak_check["all_valid"])
        self.assertEqual(len(leak_check["forbidden_features"]), 1)
        self.assertEqual(
            leak_check["forbidden_features"][0]["feature"],
            "post_treatment_residual_tumor",
        )

    def test_real_stdio_mcp_subprocess_protocol(self) -> None:
        """Spawn the real local STDIO MCP server and list/call its tools over JSON-RPC."""
        from agents.mcp import MCPServerStdio  # type: ignore[import-not-found]

        async def _verify_stdio() -> tuple[list[str], dict]:
            srv = MCPServerStdio(
                name="trace-pcr-cohort-catalog",
                params={
                    "command": sys.executable,
                    "args": ["-m", "trace_pcr_modeling.cohort_mcp_server"],
                },
            )
            async with srv:
                tools = await srv.list_tools()
                tool_names = [t.name for t in tools]
                res = await srv.call_tool(
                    "validate_features_against_dictionary",
                    {"feature_columns": ["er_status", "post_treatment_residual_tumor"]},
                )
                payload = json.loads(res.content[0].text)
                return tool_names, payload

        tool_names, payload = asyncio.run(_verify_stdio())
        self.assertIn("list_cohorts", tool_names)
        self.assertIn("get_cohort_dictionary", tool_names)
        self.assertIn("validate_features_against_dictionary", tool_names)
        self.assertFalse(payload["all_valid"])
        self.assertEqual(
            payload["forbidden_features"][0]["feature"],
            "post_treatment_residual_tumor",
        )


if __name__ == "__main__":
    unittest.main()
