"""在线 API 客户端测试：用本地假 HTTP 服务验证请求构造与响应解析。"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from codon_memory.api_client import ApiChatClient, ApiEmbedder


class FakeAPI(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        if self.path.endswith("/chat/completions"):
            resp = {"choices": [{"message": {"content": "上海"}}]}
        elif self.path.endswith("/embeddings"):
            resp = {"data": [{"index": i, "embedding": [0.1 * i + 1.0] * 4}
                             for i in range(len(body["input"]))]}
        else:
            self.send_error(404)
            return
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), FakeAPI)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_chat_client(server):
    client = ApiChatClient(model="test-chat", base_url=server, api_key="k")
    assert client.chat([{"role": "user", "content": "hi"}]) == "上海"


def test_embedder(server):
    embedder = ApiEmbedder(model="test-embed", base_url=server, api_key="k")
    vecs = embedder.embed(["a", "b"])
    assert vecs.shape == (2, 4)
    assert embedder.dim == 4


def test_missing_key_raises():
    with pytest.raises(ValueError):
        ApiChatClient(model="m", base_url="http://x", api_key="")
