import unittest

import main
from upload_limits import UploadRequestLimitMiddleware


def make_scope(path="/api/projects", headers=None):
    return {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": headers or [],
        "http_version": "1.1",
        "scheme": "http",
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 12345),
        "query_string": b"",
        "root_path": "",
        "asgi": {"version": "3.0", "spec_version": "2.3"}
    }


class UploadRequestLimitTests(unittest.IsolatedAsyncioTestCase):
    async def invoke_middleware(self, scope, messages, max_body_bytes=4):
        sent = []
        requests = iter(messages)

        async def receive():
            return next(requests)

        async def send(message):
            sent.append(message)

        async def app(inner_scope, inner_receive, inner_send):
            while True:
                message = await inner_receive()
                if message["type"] == "http.request" and not message.get("more_body"):
                    break
            await inner_send({
                "type": "http.response.start",
                "status": 200,
                "headers": []
            })
            await inner_send({
                "type": "http.response.body",
                "body": b"ok"
            })

        middleware = UploadRequestLimitMiddleware(app, max_body_bytes)
        await middleware(scope, receive, send)
        return sent

    async def test_rejects_streamed_body_over_limit(self):
        response = await self.invoke_middleware(
            make_scope(),
            [
                {"type": "http.request", "body": b"abc", "more_body": True},
                {"type": "http.request", "body": b"def", "more_body": False}
            ]
        )

        self.assertEqual(response[0]["status"], 413)

    async def test_rejects_content_length_over_limit_before_reading_body(self):
        response = await self.invoke_middleware(
            make_scope(headers=[(b"content-length", b"5")]),
            []
        )

        self.assertEqual(response[0]["status"], 413)

    async def test_does_not_limit_non_upload_routes(self):
        response = await self.invoke_middleware(
            make_scope(path="/api/stats"),
            [{"type": "http.request", "body": b"abcd", "more_body": False}],
            max_body_bytes=4
        )
        self.assertEqual(response[0]["status"], 200)

    async def test_fastapi_app_rejects_oversized_upload_content_length(self):
        scope = make_scope(headers=[
            (
                b"content-length",
                str(main.MAX_UPLOAD_REQUEST_SIZE + 1).encode("ascii")
            ),
            (b"content-type", b"multipart/form-data; boundary=test")
        ])
        sent = []

        async def receive():
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        await main.app(scope, receive, send)

        self.assertEqual(sent[0]["status"], 413)


if __name__ == "__main__":
    unittest.main()
