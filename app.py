from __future__ import annotations

import os
import tempfile
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, send_file, session, url_for
from werkzeug.utils import secure_filename

from reco.app_utils import chat_with_df, detect_language, load_data, save_chat_history
from reco.config import load_config


config = load_config()
UPLOAD_DIR = Path(tempfile.gettempdir()) / "reco_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = config.app.secret_key
app.config["MAX_CONTENT_LENGTH"] = config.app.max_upload_mb * 1024 * 1024


def _is_authenticated() -> bool:
    return session.get("authenticated") is True


def _get_messages() -> list[dict]:
    return session.get("messages", [])


def _set_messages(messages: list[dict]) -> None:
    session["messages"] = messages


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        authenticated=_is_authenticated(),
        messages=_get_messages(),
        current_file=session.get("data_filename"),
        user=session.get("user"),
    )


@app.route("/login", methods=["POST"])
def login():
    username = request.form.get("username", "")
    password = request.form.get("password", "")
    if config.app.auth_users.get(username) == password:
        session["authenticated"] = True
        session["user"] = username
        flash(f"Welcome {username}", "success")
    else:
        flash("Username or password is incorrect", "error")
    return redirect(url_for("index"))


@app.route("/logout", methods=["GET"])
def logout():
    session.clear()
    return redirect(url_for("index"))


@app.route("/upload", methods=["POST"])
def upload():
    if not _is_authenticated():
        return redirect(url_for("index"))

    if "file" not in request.files:
        flash("No file uploaded", "error")
        return redirect(url_for("index"))

    file = request.files["file"]
    if not file or file.filename == "":
        flash("No file selected", "error")
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    extension = filename.rsplit(".", 1)[-1].lower()
    if extension not in {"csv", "xlsx"}:
        flash("Unsupported file type", "error")
        return redirect(url_for("index"))

    save_path = UPLOAD_DIR / filename
    file.save(save_path)
    session["data_path"] = str(save_path)
    session["data_ext"] = extension
    session["data_filename"] = filename
    flash("File uploaded successfully", "success")
    return redirect(url_for("index"))


@app.route("/chat", methods=["POST"])
def chat():
    if not _is_authenticated():
        return redirect(url_for("index"))

    data_path = session.get("data_path")
    data_ext = session.get("data_ext")
    prompt = request.form.get("prompt", "").strip()
    api_key = request.form.get("api_key", "").strip()

    if api_key:
        session["api_key"] = api_key

    api_key = session.get("api_key")
    if not api_key:
        flash("OpenAI API key is required", "error")
        return redirect(url_for("index"))

    if not data_path or not data_ext:
        flash("Upload a file before chatting", "error")
        return redirect(url_for("index"))

    if not prompt:
        flash("Prompt cannot be empty", "error")
        return redirect(url_for("index"))

    df = load_data(data_path, data_ext)
    src_lang = detect_language(prompt)
    response = chat_with_df(df, prompt, api_key, src_lang)

    messages = _get_messages()
    messages.append({"role": "user", "type": "text", "content": prompt, "rtl": src_lang == "he"})
    if response["type"] == "text":
        messages.append(
            {
                "role": "assistant",
                "type": "text",
                "content": response["content"],
                "rtl": src_lang == "he",
            }
        )
    else:
        messages.append({"role": "assistant", "type": response["type"], "content": response["content"]})

    _set_messages(messages)
    return redirect(url_for("index"))


@app.route("/download-history", methods=["GET"])
def download_history():
    if not _is_authenticated():
        return redirect(url_for("index"))

    file_path = save_chat_history(_get_messages())
    return send_file(file_path, as_attachment=True, download_name="chat_history.html")


@app.route("/clear", methods=["POST"])
def clear_chat():
    if not _is_authenticated():
        return redirect(url_for("index"))
    session["messages"] = []
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)
