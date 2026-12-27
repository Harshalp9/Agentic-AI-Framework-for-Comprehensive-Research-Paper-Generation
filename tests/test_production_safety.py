import asyncio
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import paper
import storage
from fastapi import HTTPException

import api.main as api


class ProductionSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_requires_a_database_response(self):
        connection = SimpleNamespace(execute=AsyncMock(return_value=1))
        manager = AsyncMock()
        manager.__aenter__.return_value = connection
        manager.__aexit__.return_value = None
        fake_engine = SimpleNamespace(connect=lambda: manager)
        with patch.object(api.storage, "engine", fake_engine):
            self.assertEqual(await api.health(), {"status": "ok"})
            connection.execute.side_effect = RuntimeError("private database detail")
            with self.assertRaises(HTTPException) as raised:
                await api.health()
        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(raised.exception.detail, "Service temporarily unavailable.")

    async def test_authentication_routes_are_rate_limited(self):
        with patch.object(api, "_auth_limit_buckets", OrderedDict()):
            transport = httpx.ASGITransport(app=api.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                responses = [
                    await client.post("/api/v1/auth/login", json={})
                    for _ in range(31)
                ]
        self.assertEqual([response.status_code for response in responses[:30]], [422] * 30)
        self.assertEqual(responses[-1].status_code, 429)
        self.assertIn("Retry-After", responses[-1].headers)

    async def test_two_workers_cannot_claim_one_queued_project(self):
        original_engine, original_session = storage.engine, storage.Session
        with tempfile.TemporaryDirectory() as temporary:
            test_engine = storage.create_async_engine(
                f"sqlite+aiosqlite:///{Path(temporary) / 'queue.sqlite'}",
                poolclass=storage.NullPool,
            )
            storage.engine = test_engine
            storage.Session = storage.async_sessionmaker(test_engine, expire_on_commit=False)
            try:
                await storage.initialize()
                await storage.register_user(
                    "owner", "owner@vit.edu", "hash", is_verified=True,
                    code_hash=None, expires_at=None, sent_at=None,
                )
                await storage.create_project("queued-run", "owner", "Research project description")
                await storage.update_project(
                    "queued-run", "queued",
                    input_data={"__initial__": {"project_description": "saved input"}},
                )
                first, second = await asyncio.gather(
                    storage.claim_next_queued_project(),
                    storage.claim_next_queued_project(),
                )
                claims = [claim for claim in (first, second) if claim is not None]
                self.assertEqual(len(claims), 1)
                self.assertEqual(claims[0]["run_id"], "queued-run")
                self.assertEqual(
                    (await storage.stored_projects())[0]["status"], "running"
                )
            finally:
                storage.engine, storage.Session = original_engine, original_session
                await test_engine.dispose()

    def test_exports_use_separate_run_directories(self):
        original_exports = (paper.export_docx, paper.export_pdf, paper.export_latex)

        def fake_export(extension):
            def export(_state, directory):
                path = Path(directory) / f"PaperForge_Final.{extension}"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("test", encoding="utf-8")
                return str(path)
            return export

        paper.export_docx, paper.export_pdf, paper.export_latex = (
            fake_export(extension) for extension in ("docx", "pdf", "tex")
        )
        try:
            with tempfile.TemporaryDirectory() as temporary:
                run_outputs = []
                for run_id in ("run-a", "run-b"):
                    result = paper.document_export_node({
                        "final_validation_status": "pass",
                        "revision_count": 0,
                        "max_revisions": 1,
                        "output_files": [],
                        "output_dir": str(Path(temporary) / run_id),
                    })
                    run_outputs.append(result["output_files"])
                self.assertTrue(set(run_outputs[0]).isdisjoint(run_outputs[1]))
                self.assertTrue(all(Path(path).is_file() for paths in run_outputs for path in paths))
        finally:
            paper.export_docx, paper.export_pdf, paper.export_latex = original_exports

    def test_provider_timeouts_are_retried_but_bad_requests_are_not(self):
        timeout_error = SimpleNamespace(status_code=408)
        bad_request_error = SimpleNamespace(status_code=400)
        self.assertTrue(paper._should_retry(timeout_error))
        self.assertFalse(paper._should_retry(bad_request_error))


if __name__ == "__main__":
    unittest.main()
