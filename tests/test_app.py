import io
import tempfile

import pandas as pd

import app as flask_app


def _login(client):
    return client.post(
        "/login",
        data={"username": "sagi_r@malam.com", "password": "Ichilov!2024"},
        follow_redirects=True,
    )


def test_login_success():
    client = flask_app.app.test_client()
    response = _login(client)
    assert b"Welcome" in response.data


def test_upload_and_chat(monkeypatch):
    client = flask_app.app.test_client()
    _login(client)

    monkeypatch.setattr(flask_app, "load_data", lambda path, ext: pd.DataFrame({"a": [1]}))
    monkeypatch.setattr(flask_app, "detect_language", lambda text: "en")
    monkeypatch.setattr(
        flask_app,
        "chat_with_df",
        lambda df, prompt, api_key, src_lang: {"type": "text", "content": "mock response"},
    )

    data = {"file": (io.BytesIO(b"col\n1\n"), "sample.csv")}
    upload_response = client.post("/upload", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert b"File uploaded successfully" in upload_response.data

    chat_response = client.post(
        "/chat",
        data={"prompt": "hello", "api_key": "test-key"},
        follow_redirects=True,
    )
    assert b"mock response" in chat_response.data


def test_download_history(monkeypatch):
    client = flask_app.app.test_client()
    _login(client)

    with client.session_transaction() as session:
        session["messages"] = [{"role": "assistant", "type": "text", "content": "hi"}]

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
    temp_file.write(b"<html>ok</html>")
    temp_file.close()

    monkeypatch.setattr(flask_app, "save_chat_history", lambda messages: temp_file.name)
    response = client.get("/download-history")
    assert response.status_code == 200
    assert b"ok" in response.data
