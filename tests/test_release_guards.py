import asyncio
from unittest.mock import AsyncMock

from metricmd.api import inject


def test_injection_validation():
    for body in ([], {"seed": True}, {"type": "unknown"}, {"seed": -1}):
        request = AsyncMock()
        request.json.return_value = body
        assert asyncio.run(inject(request)).status_code == 422
