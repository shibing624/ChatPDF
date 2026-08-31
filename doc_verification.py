# -*- coding: utf-8 -*-
"""
@author:Sketchjar(oss@stipple.sh)
@description: 可选的文档真伪校验（Stipple）— 上传文档入库前的信任门控

Optional document trust verification for ChatPDF. Before a document's text
is added to the corpus, verify the document itself with the Stipple API
(https://www.stipple.sh) — forensic authenticity (tamper risk band +
per-signal evidence) and AI-written-prose probability.

Why: ChatPDF answers from the corpus as ground truth. A tampered payslip or
an AI-generated fake report chunks and embeds exactly like a real document,
and every retrieval hit on it returns confidently wrong context. Attaching
a trust verdict to the corpus metadata lets the UI/API show which sources
are verified.

Free anonymous tier: no API key required. Set STIPPLE_API_KEY for your own
metering. All functions are best-effort: failures return None and never
break the RAG flow.

Usage:
    from doc_verification import verify_document
    verdict = verify_document("report.pdf")
    # {'authenticity': {'risk_band': 'low', 'warrant_id': 'warrant_...', ...},
    #  'ai_text': {'applicable': True, 'probability': 0.08, ...}}

Enable in Rag.add_corpus by passing verify=True (see rag.py changes).
"""
import json
import os
import urllib.request
import uuid
from pathlib import Path
from typing import Optional

STIPPLE_BASE_URL = os.getenv("STIPPLE_BASE_URL", "https://www.stipple.sh")
REQUEST_TIMEOUT = 300  # seconds


def _headers() -> dict:
    headers = {
        "User-Agent": "chatpdf-stipple/1.0",
        "Accept": "application/json",
    }
    api_key = os.getenv("STIPPLE_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    return headers


def _post_file(endpoint: str, file_path: str) -> Optional[dict]:
    """上传文档到 Stipple 端点（multipart），失败返回 None（best-effort）。"""
    try:
        path = Path(file_path)
        boundary = "----chatpdf-stipple" + uuid.uuid4().hex
        with open(path, "rb") as f:
            content = f.read()
        body = b"".join(
            [
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="file"; '
                    f'filename="{path.name}"\r\n'
                    "Content-Type: application/octet-stream\r\n\r\n"
                ).encode(),
                content,
                b"\r\n",
                f"--{boundary}--\r\n".encode(),
            ]
        )
        req = urllib.request.Request(
            STIPPLE_BASE_URL + endpoint,
            data=body,
            method="POST",
            headers={
                **_headers(),
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            return json.loads(resp.read().decode())
    except Exception:  # noqa: BLE001 - 校验是 best-effort，不阻断主流程
        return None


def verify_document(file_path: str) -> Optional[dict]:
    """文档真伪校验：法证式 authenticity + AI 文本检测。失败返回 None。"""
    block: dict = {}
    warrant = _post_file("/v1/warrants", file_path)
    if warrant:
        block["authenticity"] = {
            "warrant_id": warrant.get("warrant_id"),
            "risk_band": warrant.get("risk_band"),
            "risk_score": warrant.get("risk_score"),
            "inspection_quality": warrant.get("inspection_quality"),
            "recommended_action": warrant.get("recommended_action"),
            "summary": warrant.get("summary"),
        }
    else:
        return None
    ai = _post_file("/v1/detect-ai-text", file_path)
    if ai:
        block["ai_text"] = (
            {"applicable": False}
            if ai.get("applicable") is False
            else {
                "applicable": True,
                "probability": ai.get("probability"),
                "lean": ai.get("lean"),
                "tells": ai.get("tells"),
            }
        )
    return block
