"""Local demo HTTP inference gateway. Bound to loopback, not a production server."""
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socket import timeout

MAX_IMAGE = 1_048_576
MAX_BODY = 4 * ((MAX_IMAGE + 2) // 3) + 128


def iris(data):
    from training.iris.predict import predict

    values = data.get("values")
    if (not isinstance(values, list) or len(values) != 4 or
            any(type(x) not in (int, float) or not 0.1 <= x <= 20 for x in values)):
        raise ValueError("Expected four measurements in cm, each between 0.1 and 20.")
    return predict(values)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(8)

    def log_message(self, format, *args):
        # Don't log arbitrary request lines or auth/configuration.
        pass

    def reply(self, status, body):
        payload = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"status": "ok"})
        else:
            self.reply(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        try:
            handler = {"/predict/iris": iris}.get(self.path)
            if handler is None:
                self.reply(404, {"error": "Unknown endpoint"})
                return
            if self.headers.get_content_type() != "application/json":
                self.reply(415, {"error": "Expected application/json"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= MAX_BODY:
                self.reply(413, {"error": "Invalid request size"})
                return
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict):
                raise ValueError("Expected an object")
            self.reply(200, handler(data))
        except (ValueError, RecursionError, UnicodeError):
            self.reply(400, {"error": "Invalid parameters or unreadable image"})
        except (BrokenPipeError, ConnectionResetError, timeout):
            return
        except Exception:
            logging.exception("Inference error")
            self.reply(503, {"error": "Model unavailable"})


if __name__ == "__main__":
    port = int(os.getenv("MODEL_PORT", "8765"))
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Local inference API: http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
