import base64
import io
import re
import tempfile
from typing import Dict, Any

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from langdetect import detect
from pandasai import SmartDataframe
from pandasai.llm.openai import OpenAI

matplotlib.use("Agg")


def detect_language(text: str) -> str:
    try:
        return detect(text)
    except Exception:
        return "en"


def reverse_hebrew_text(text: str, src_lang: str) -> str:
    try:
        if src_lang == "he" and detect(text) == "he":
            return text[::-1]
        return text
    except Exception:
        return text


def format_numbers(text: Any, is_currency: bool = False, is_avg: bool = False) -> Any:
    def replacer(match: re.Match) -> str:
        number = match.group()
        if "." in number:
            if is_avg:
                return f"{float(number):,.2f}"
            return f"{int(float(number)):,}"
        return f"{int(number):,}"

    if isinstance(text, (int, float)):
        if is_currency:
            if isinstance(text, float) or "." in str(text):
                return f"₪{text:,.2f}"
            return f"₪{int(text):,}"
        if is_avg:
            if isinstance(text, float) or "." in str(text):
                return f"{text:,.2f}"
            return f"{int(text):,}"
        return f"{int(text):,}"
    if isinstance(text, str):
        parts = re.split(r"(\d{4}-\d{1,2}-\d{1,2}|\b\d{4}\b)", text)
        formatted_parts = []
        for part in parts:
            if re.match(r"\d{4}-\d{1,2}-\d{1,2}|\b\d{4}\b", part):
                formatted_parts.append(part)
            else:
                formatted_parts.append(re.sub(r"\b\d+\.\d+\b|\b\d+\b", replacer, part))
        return "".join(formatted_parts)
    return text


def load_data(file_path: str, file_extension: str) -> pd.DataFrame:
    if file_extension == "csv":
        return pd.read_csv(file_path)
    if file_extension == "xlsx":
        return pd.read_excel(file_path)
    raise ValueError(f"Unsupported file extension: {file_extension}")


def _figure_to_base64(fig: plt.Figure) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def chat_with_df(df: pd.DataFrame, prompt: str, api_key: str, src_lang: str) -> Dict[str, Any]:
    llm = OpenAI(api_token=api_key)
    pandas_ai = SmartDataframe(df, config={"llm": llm})

    try:
        result = pandas_ai.chat(prompt)
    except Exception as exc:
        return {"type": "text", "content": f"Error during chat with CSV: {exc}"}

    fig_number = plt.get_fignums()
    if fig_number:
        fig = plt.gcf()
        ax = plt.gca()
        if src_lang == "he":
            ax.set_title(reverse_hebrew_text(ax.get_title(), src_lang))
            ax.set_xlabel(reverse_hebrew_text(ax.get_xlabel(), src_lang))
            ax.set_ylabel(reverse_hebrew_text(ax.get_ylabel(), src_lang))
            ax.set_xticklabels([reverse_hebrew_text(label.get_text(), src_lang) for label in ax.get_xticklabels()])
            ax.set_yticklabels([reverse_hebrew_text(label.get_text(), src_lang) for label in ax.get_yticklabels()])
        img_b64 = _figure_to_base64(fig)
        plt.close(fig)
        return {"type": "image", "content": img_b64}

    if isinstance(result, pd.DataFrame):
        return {"type": "table", "content": result.to_html(index=False)}

    is_currency = "₪" in prompt or "budget" in prompt or "expenses" in prompt or "prices" in prompt
    is_avg = "average" in prompt or "mean" in prompt
    formatted = format_numbers(result, is_currency=is_currency, is_avg=is_avg)
    return {"type": "text", "content": formatted}


def save_chat_history(messages: list[Dict[str, Any]]) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as handle:
        handle.write("<html><body>".encode())
        for message in messages:
            role = "User" if message["role"] == "user" else "Assistant"
            if message["type"] == "image":
                img_tag = f"<img src='data:image/png;base64,{message['content']}' />"
                handle.write(f"<div><b>{role}:</b><br>{img_tag}</div>".encode())
            else:
                handle.write(f"<div><b>{role}:</b> {message['content']}</div>".encode())
        handle.write("</body></html>".encode())
        return handle.name
