"""Connect a local interface to the user's own active Kaggle Jupyter kernel.

A private VSCode-compatible Jupyter URL is a credential: never log, save, or share it.
"""
import json
import uuid
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

RESULT_PREFIX = "MURAD_REMOTE_RESULT:"


def _urls(connection_url: str, kernel_id: str | None = None) -> str:
    parts = urlsplit(connection_url.strip())
    if parts.scheme != "https" or not parts.netloc or parts.username or parts.password:
        raise ValueError("Enter the private HTTPS VSCode-compatible Kaggle Jupyter URL.")
    base = parts.path.rstrip("/")
    if base.endswith("/lab") or base.endswith("/tree"):
        base = base.rsplit("/", 1)[0]
    if kernel_id is None:
        return urlunsplit(("https", parts.netloc, base + "/api/sessions", parts.query, ""))
    if not kernel_id or not all(c.isalnum() or c in "-_" for c in kernel_id):
        raise ValueError("Invalid kernel ID.")
    return urlunsplit(("wss", parts.netloc, base + f"/api/kernels/{kernel_id}/channels", parts.query, ""))


def _choose_kernel(sessions: list[dict]) -> str:
    if not isinstance(sessions, list):
        raise RuntimeError("Kaggle did not return a Jupyter session list.")
    candidates = [s for s in sessions if s.get("kernel", {}).get("id")]
    notebook = [s for s in candidates if s.get("path", "").endswith("__notebook_source__.ipynb")]
    if len(notebook) == 1:
        return notebook[0]["kernel"]["id"]
    if len(candidates) == 1:
        return candidates[0]["kernel"]["id"]
    raise RuntimeError("No unique active Kaggle notebook kernel found. Open the demo notebook and run its setup.")


def _make_code(question: str | None, include_explanation: bool = True) -> str:
    if question is None:
        call = "murad_remote_status()"
    else:
        if not isinstance(question, str) or not question.strip() or len(question) > 1500:
            raise ValueError("Enter an Arabic question of 1–1500 characters.")
        # repr() produces a Python string literal, not executable user code.
        call = f"murad_remote_predict({question!r}, include_explanation={bool(include_explanation)!r})"
    return "import json as _murad_json\nprint(" + repr(RESULT_PREFIX) + " + _murad_json.dumps(" + call + ", ensure_ascii=False))"


def _execute(connection_url: str, code: str) -> dict:
    import requests
    import websocket

    sessions_url = _urls(connection_url)
    try:
        response = requests.get(sessions_url, timeout=30, allow_redirects=False)
    except requests.RequestException:
        raise RuntimeError("Unable to reach Kaggle Jupyter. Check the private URL and internet connection.") from None
    if response.status_code != 200:
        raise RuntimeError(f"Kaggle returned HTTP {response.status_code}. Refresh the private URL and ensure the notebook is running.")
    try:
        session_data = response.json()
    except ValueError:
        raise RuntimeError("The endpoint is not a Jupyter JSON API. Copy the VSCode-compatible URL again.") from None
    ws_url = _urls(connection_url, _choose_kernel(session_data))
    msg_id = uuid.uuid4().hex
    message = {
        "header": {"msg_id": msg_id, "username": "murad-local", "session": uuid.uuid4().hex,
                   "date": datetime.now(timezone.utc).isoformat(), "msg_type": "execute_request", "version": "5.3"},
        "parent_header": {}, "metadata": {}, "channel": "shell", "buffers": [],
        "content": {"code": code, "silent": False, "store_history": False,
                    "user_expressions": {}, "allow_stdin": False, "stop_on_error": True},
    }
    try:
        ws = websocket.create_connection(ws_url, timeout=180, redirect_limit=0)
    except Exception:
        raise RuntimeError("Could not connect to the Kaggle kernel. Check that the session is active and the URL is current.") from None
    try:
        ws.send(json.dumps(message))
        output = ""
        while True:
            try:
                msg = json.loads(ws.recv())
            except (ValueError, websocket.WebSocketException, OSError):
                raise RuntimeError("The Jupyter connection closed or timed out before returning a prediction.") from None
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            message_type = msg.get("header", {}).get("msg_type")
            content = msg.get("content", {})
            if message_type == "stream":
                output += content.get("text", "")
            elif message_type == "error" or (message_type == "execute_reply" and content.get("status") == "error"):
                # Avoid relaying tracebacks that might reveal credentials or paths.
                raise RuntimeError("Remote inference failed. Verify that the V6 setup and murad_remote_predict functions completed in Kaggle.")
            elif message_type == "status" and content.get("execution_state") == "idle":
                break
        for line in reversed(output.splitlines()):
            if line.startswith(RESULT_PREFIX):
                result = json.loads(line[len(RESULT_PREFIX):])
                if not isinstance(result, dict):
                    raise RuntimeError("Invalid response from remote kernel.")
                return result
        raise RuntimeError("The Kaggle kernel returned no prediction. Run the demonstration function first.")
    finally:
        ws.close()


def check_remote(connection_url: str) -> dict:
    return _execute(connection_url, _make_code(None))


def classify_remote(connection_url: str, question: str, include_explanation: bool = True) -> dict:
    result = _execute(connection_url, _make_code(question, include_explanation))
    if result.get("pipeline") != "V6_Dynamic_Few_Shot" or not result.get("intent"):
        raise RuntimeError("The connected kernel did not return a V6 prediction.")
    return result
