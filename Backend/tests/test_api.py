import base64
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request

from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
DATASET_DIR = PROJECT_ROOT / "Dataset"
PYTHON_EXE = sys.executable


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_request(
    port: int,
    path: str,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method=method,
        headers=headers or {},
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def _wait_until_ready(port: int) -> None:
    for _ in range(60):
        try:
            status, _, _ = _http_request(port, "/health")
            if status == 200:
                return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Uvicorn test server on port {port} did not become ready in time.")


class TestBackendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.port = _find_free_port()
        cls.proc = subprocess.Popen(
            [
                PYTHON_EXE,
                "-m",
                "uvicorn",
                "app.main:app",
                "--app-dir",
                str(BACKEND_DIR),
                "--host",
                "127.0.0.1",
                "--port",
                str(cls.port),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        _wait_until_ready(cls.port)

        cls.frontal_bytes = (
            DATASET_DIR / "valid/patient64541/study1/view1_frontal.jpg"
        ).read_bytes()
        cls.lateral_bytes = (
            DATASET_DIR / "valid/patient64542/study1/view2_lateral.jpg"
        ).read_bytes()
        cls.frontal_b64 = base64.b64encode(cls.frontal_bytes).decode("ascii")
        cls.lateral_b64 = base64.b64encode(cls.lateral_bytes).decode("ascii")

        png_buf = io.BytesIO()
        Image.open(io.BytesIO(cls.frontal_bytes)).convert("RGB").save(png_buf, format="PNG")
        cls.png_bytes = png_buf.getvalue()

        gif_buf = io.BytesIO()
        Image.new("RGB", (16, 16)).save(gif_buf, format="GIF")
        cls.gif_bytes = gif_buf.getvalue()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.proc.terminate()
        cls.proc.wait(timeout=10)
        if cls.proc.stdout:
            cls.proc.stdout.close()

    def test_health_and_cors(self) -> None:
        status, headers, body = _http_request(
            self.port,
            "/health",
            headers={"Origin": "http://localhost:5173"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("access-control-allow-origin"), "http://localhost:5173")
        payload = json.loads(body)
        self.assertTrue(payload["connected"])
        self.assertTrue(payload["modelLoaded"])
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["backbone"], "densenet121")
        self.assertEqual(payload["modalities"], ["image", "tabular_metadata"])
        self.assertIsNotNone(payload["trainingSummary"])

    def test_analyze_frontal_json_and_gradcam(self) -> None:
        req_body = json.dumps(
            {
                "imageBase64": f"data:image/jpeg;base64,{self.frontal_b64}",
                "filename": "view1_frontal.jpg",
                "metadata": {
                    "age": 73,
                    "sex": "Male",
                    "viewPosition": "Frontal",
                    "projection": "AP",
                },
            }
        ).encode("utf-8")
        status, headers, body = _http_request(
            self.port,
            "/analyze",
            method="POST",
            data=req_body,
            headers={
                "Content-Type": "application/json",
                "Origin": "http://127.0.0.1:5173",
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("access-control-allow-origin"), "http://127.0.0.1:5173")
        payload = json.loads(body)
        scores = [item["score"] for item in payload["scores"]]
        self.assertEqual(len(scores), 14)
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0.0 <= s <= 1.0 for s in scores))
        self.assertTrue(payload["explanation"]["imageUrl"].startswith("data:image/png;base64,"))
        self.assertIn("Qualitative visualization", payload["explanation"]["note"])

    def test_analyze_lateral_forces_unknown_projection(self) -> None:
        req_body = json.dumps(
            {
                "imageBase64": self.lateral_b64,
                "filename": "view2_lateral.jpg",
                "metadata": {
                    "age": 70,
                    "sex": "Male",
                    "viewPosition": "Lateral",
                    "projection": "AP",
                },
            }
        ).encode("utf-8")
        status, _, body = _http_request(
            self.port,
            "/analyze",
            method="POST",
            data=req_body,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["metadataApplied"]["projection"], "Unknown")
        self.assertEqual(len(payload["scores"]), 14)

    def test_analyze_multipart_png(self) -> None:
        boundary = "----UnitTestBoundary98765"
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="age"\r\n\r\n55\r\n'.encode(),
            f'--{boundary}\r\nContent-Disposition: form-data; name="sex"\r\n\r\nFemale\r\n'.encode(),
            f'--{boundary}\r\nContent-Disposition: form-data; name="viewPosition"\r\n\r\nFrontal\r\n'.encode(),
            f'--{boundary}\r\nContent-Disposition: form-data; name="projection"\r\n\r\nPA\r\n'.encode(),
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
                f'filename="sample.png"\r\nContent-Type: image/png\r\n\r\n'
            ).encode()
            + self.png_bytes
            + b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
        status, _, body = _http_request(
            self.port,
            "/analyze",
            method="POST",
            data=b"".join(parts),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["metadataApplied"]["projection"], "PA")
        self.assertEqual(len(payload["scores"]), 14)

    def test_pii_and_image_validation_guards(self) -> None:
        cases = [
            ({"imageBase64": self.frontal_b64, "metadata": {"patientId": "123"}}, 400),
            ({"imageBase64": self.frontal_b64, "name": "Jane Doe", "metadata": {}}, 400),
            ({"imageBase64": self.frontal_b64, "metadata": {"dob": "1980-05-01"}}, 400),
            ({"imageBase64": self.frontal_b64, "metadata": {"age": 150}}, 422),
            ({"imageBase64": self.frontal_b64, "metadata": {"sex": "Invalid"}}, 422),
            ({"imageBase64": base64.b64encode(b"corrupt").decode(), "metadata": {}}, 400),
            ({"imageBase64": base64.b64encode(self.gif_bytes).decode(), "metadata": {}}, 415),
            (
                {
                    "imageBase64": base64.b64encode(b"x" * (10 * 1024 * 1024 + 1)).decode(),
                    "metadata": {},
                },
                413,
            ),
        ]
        for body_obj, expected_status in cases:
            status, _, _ = _http_request(
                self.port,
                "/analyze",
                method="POST",
                data=json.dumps(body_obj).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status, expected_status, f"Failed for {list(body_obj.keys())}")


class TestMissingCheckpointGuard(unittest.TestCase):
    def test_missing_checkpoint_returns_503(self) -> None:
        port = _find_free_port()
        env = os.environ.copy()
        env["CHEXPERT_CHECKPOINT_PATH"] = str(BACKEND_DIR / "artifacts/nonexistent_ckpt.pt")
        proc = subprocess.Popen(
            [
                PYTHON_EXE,
                "-m",
                "uvicorn",
                "app.main:app",
                "--app-dir",
                str(BACKEND_DIR),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        try:
            _wait_until_ready(port)
            st_h, _, body_h = _http_request(port, "/health")
            self.assertEqual(st_h, 200)
            hj = json.loads(body_h)
            self.assertTrue(hj["connected"])
            self.assertFalse(hj["modelLoaded"])
            self.assertEqual(hj["status"], "model_not_loaded")

            raw = (DATASET_DIR / "valid/patient64541/study1/view1_frontal.jpg").read_bytes()
            b64 = base64.b64encode(raw).decode("ascii")
            st_a, _, _ = _http_request(
                port,
                "/analyze",
                method="POST",
                data=json.dumps({"imageBase64": b64, "metadata": {}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_a, 503)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
            if proc.stdout:
                proc.stdout.close()


if __name__ == "__main__":
    unittest.main()
