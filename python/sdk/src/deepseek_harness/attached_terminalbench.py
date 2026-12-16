"""Check task identity before an attached Web runtime can use Harbor tools."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


def _unique_cases(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    cases: dict[str, Any] = {}
    for case, digest in pairs:
        if case in cases:
            raise ValueError("TerminalBench manifest contains a duplicate case")
        cases[case] = digest
    return cases


@dataclass(frozen=True)
class AttachedTerminalBench:
    """One deployed dataset and its approved instructions and execution origin."""

    version: str
    origin: str
    instructions: Mapping[str, str]

    @classmethod
    def from_environment(cls) -> AttachedTerminalBench | None:
        """Load an optional policy once; partial configuration prevents startup."""
        version = os.environ.get("DSH_ATTACHED_TB_VERSION", "").strip()
        origin = os.environ.get("DSH_ATTACHED_TB_EXEC_ORIGIN", "").strip()
        manifest = os.environ.get("DSH_ATTACHED_TB_CASE_MANIFEST", "").strip()
        if not (version or origin or manifest):
            return None
        if not re.fullmatch(r"TB[1-9][0-9]*", version):
            raise ValueError("DSH_ATTACHED_TB_VERSION must be a TerminalBench version such as TB40")
        match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})", origin)
        if match is None or int(match[1]) > 65535:
            raise ValueError("DSH_ATTACHED_TB_EXEC_ORIGIN must name an explicit loopback port")
        path = Path(manifest)
        if not path.is_absolute():
            raise ValueError("DSH_ATTACHED_TB_CASE_MANIFEST must be an absolute path")
        cases = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_cases)
        if not isinstance(cases, dict) or not cases or not all(
            re.fullmatch(r"[a-z0-9][a-z0-9_-]*", case)
            and isinstance(digest, str)
            and re.fullmatch(r"[0-9a-f]{64}", digest)
            for case, digest in cases.items()
        ):
            raise ValueError("TerminalBench manifest must map approved case IDs to instruction SHA-256 digests")
        return cls(version, origin, MappingProxyType(cases))

    def allows(
        self, *, task: dict[str, Any], exec_endpoint: str, callback_url: str,
        instruction: str, history: object, request_id: str, evaluation_id: str,
        requested_session: str | None,
    ) -> bool:
        """Allow only the deployed task, exact instruction and matching result recipient."""
        if not (
            task.get("benchmark") == "terminalbench"
            and task.get("dataset_version") == self.version
            and task.get("cwd") == "/app"
            and task.get("agent_preset") == "benchmark-task"
            and exec_endpoint == self.origin
            and task.get("llm") is None
            and history is None
            and request_id and evaluation_id
            and requested_session
        ):
            return False
        match = re.fullmatch(r"session-([0-9a-f]{32})", requested_session)
        if match is None or callback_url != f"{self.origin}/jobs/{match[1]}/backend-result":
            return False
        case = task.get("case_id")
        if not isinstance(case, str) or task.get("task_id") != case:
            return False
        expected = self.instructions.get(case)
        return expected is not None and hashlib.sha256(instruction.strip().encode()).hexdigest() == expected
