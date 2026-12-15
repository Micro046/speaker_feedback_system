import asyncio

import httpx

from speaker_feedback.reporting.combined_recommendations import FreeRoutePacer


def test_shared_schedule_and_retry_after():
    async def run():
        pacer = FreeRoutePacer(interval=0.01)
        starts = []

        async def send():
            await pacer.before_request(None)
            starts.append(asyncio.get_running_loop().time())

        await asyncio.gather(send(), send(), send())
        assert starts[-1] - starts[0] >= 0.019
        await pacer.after_response(httpx.Response(429, headers={"retry-after": "30"}))
        assert pacer.next_start >= starts[-1] + 30

    asyncio.run(run())
