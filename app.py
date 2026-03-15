import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import requests
import streamlit as st


st.set_page_config(page_title="My AI Chat", layout="wide")

API_URL = "https://router.huggingface.co/v1/chat/completions"
MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
CHATS_DIR = Path("chats")
MEMORY_FILE = Path("memory.json")
DEFAULT_APP_STATE = {
    "last_active_chat_id": None,
    "user_memory": {},
}


def ensure_project_files() -> None:
    CHATS_DIR.mkdir(exist_ok=True)
    if not MEMORY_FILE.exists():
        save_json_file(MEMORY_FILE, DEFAULT_APP_STATE)


def load_json_file(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def save_json_file(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def current_timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def format_timestamp(timestamp: str) -> str:
    try:
        return datetime.fromisoformat(timestamp).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return timestamp


def generate_title(messages: List[Dict[str, str]], fallback_timestamp: str) -> str:
    for message in messages:
        if message.get("role") == "user":
            content = " ".join(message.get("content", "").split())
            if content:
                return f"{content[:36]}..." if len(content) > 36 else content
    return f"New Chat ({format_timestamp(fallback_timestamp)})"


def normalize_chat(chat_data: Any, fallback_id: str) -> Dict[str, Any]:
    if isinstance(chat_data, list):
        chat_data = {
            "chat_id": fallback_id,
            "title": fallback_id,
            "created_at": current_timestamp(),
            "updated_at": current_timestamp(),
            "messages": chat_data,
        }

    chat_id = str(chat_data.get("chat_id") or chat_data.get("id") or fallback_id)
    created_at = chat_data.get("created_at") or current_timestamp()
    updated_at = chat_data.get("updated_at") or created_at
    messages = chat_data.get("messages", [])
    if not isinstance(messages, list):
        messages = []

    return {
        "chat_id": chat_id,
        "title": chat_data.get("title") or generate_title(messages, created_at),
        "created_at": created_at,
        "updated_at": updated_at,
        "messages": messages,
    }


def chat_path(chat_id: str) -> Path:
    return CHATS_DIR / f"{chat_id}.json"


def load_all_chats() -> Dict[str, Dict[str, Any]]:
    chats: Dict[str, Dict[str, Any]] = {}
    for path in sorted(CHATS_DIR.glob("*.json")):
        raw_data = load_json_file(path, None)
        if raw_data is None:
            continue
        chat = normalize_chat(raw_data, path.stem)
        chats[chat["chat_id"]] = chat
    return chats


def load_memory() -> Dict[str, Any]:
    memory = load_json_file(MEMORY_FILE, DEFAULT_APP_STATE.copy())
    if not isinstance(memory, dict):
        return DEFAULT_APP_STATE.copy()

    if "user_memory" not in memory:
        legacy_user_memory = {
            key: value
            for key, value in memory.items()
            if key != "last_active_chat_id"
        }
        memory = {
            "last_active_chat_id": memory.get("last_active_chat_id"),
            "user_memory": legacy_user_memory,
        }

    if not isinstance(memory.get("user_memory"), dict):
        memory["user_memory"] = {}

    return {
        "last_active_chat_id": memory.get("last_active_chat_id"),
        "user_memory": memory.get("user_memory", {}),
    }


def save_memory_file(active_chat_id: Optional[str], user_memory: Dict[str, Any]) -> None:
    save_json_file(
        MEMORY_FILE,
        {
            "last_active_chat_id": active_chat_id,
            "user_memory": user_memory,
        },
    )


def persist_memory_state() -> None:
    save_memory_file(
        st.session_state.get("active_chat_id"),
        st.session_state.get("user_memory", {}),
    )


def normalize_memory_value(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        cleaned = []
        seen = set()
        for item in value:
            normalized_item = normalize_memory_value(item)
            marker = json.dumps(normalized_item, ensure_ascii=False, sort_keys=True)
            if normalized_item in ("", None, [], {}):
                continue
            if marker not in seen:
                seen.add(marker)
                cleaned.append(normalized_item)
        return cleaned
    if isinstance(value, dict):
        return {
            key: normalize_memory_value(item)
            for key, item in value.items()
            if normalize_memory_value(item) not in ("", None, [], {})
        }
    return value


def merge_memory(existing: Dict[str, Any], new_data: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(existing)

    for key, value in new_data.items():
        normalized_value = normalize_memory_value(value)
        if normalized_value in ("", None, [], {}):
            continue

        if key in merged and isinstance(merged[key], dict) and isinstance(normalized_value, dict):
            merged[key] = merge_memory(merged[key], normalized_value)
        elif key in merged and isinstance(merged[key], list):
            existing_list = merged[key]
            new_items = normalized_value if isinstance(normalized_value, list) else [normalized_value]
            combined = existing_list + new_items
            merged[key] = normalize_memory_value(combined)
        elif key in merged and isinstance(normalized_value, list) and not isinstance(merged[key], list):
            merged[key] = normalize_memory_value([merged[key]] + normalized_value)
        else:
            merged[key] = normalized_value

    return normalize_memory_value(merged)


def parse_json_object(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}

    return {}


def build_system_prompt(user_memory: Dict[str, Any]) -> str:
    prompt = (
        "You are a helpful, friendly AI assistant. "
        "Use any saved user memory to personalize your responses when it is relevant. "
        "Do not mention the memory file directly. "
        "If the current conversation conflicts with saved memory, trust the current conversation."
    )

    if user_memory:
        prompt += "\n\nSaved user memory:\n" + json.dumps(user_memory, ensure_ascii=False, indent=2)

    return prompt


def build_model_messages(
    chat_messages: List[Dict[str, str]], user_memory: Dict[str, Any]
) -> List[Dict[str, str]]:
    return [{"role": "system", "content": build_system_prompt(user_memory)}] + list(chat_messages)


def sorted_chat_ids(chats: Dict[str, Dict[str, Any]]) -> List[str]:
    return sorted(
        chats.keys(),
        key=lambda chat_id: chats[chat_id].get("updated_at", ""),
        reverse=True,
    )


def create_chat() -> Dict[str, Any]:
    timestamp = current_timestamp()
    chat_id = datetime.now().strftime("%Y%m%d%H%M%S%f")
    return {
        "chat_id": chat_id,
        "title": f"New Chat ({format_timestamp(timestamp)})",
        "created_at": timestamp,
        "updated_at": timestamp,
        "messages": [],
    }


def save_chat(chat: Dict[str, Any]) -> Dict[str, Any]:
    chat["title"] = generate_title(chat.get("messages", []), chat["created_at"])
    chat["updated_at"] = current_timestamp()
    save_json_file(chat_path(chat["chat_id"]), chat)
    return chat


def initialize_state() -> None:
    ensure_project_files()
    memory_state = load_memory()

    if "chats" not in st.session_state:
        st.session_state.chats = load_all_chats()

    if "active_chat_id" not in st.session_state:
        remembered_chat_id = memory_state.get("last_active_chat_id")
        if remembered_chat_id in st.session_state.chats:
            st.session_state.active_chat_id = remembered_chat_id
        else:
            chat_ids = sorted_chat_ids(st.session_state.chats)
            st.session_state.active_chat_id = chat_ids[0] if chat_ids else None

    if "user_memory" not in st.session_state:
        st.session_state.user_memory = memory_state.get("user_memory", {})

    if "api_test_reply" not in st.session_state:
        st.session_state.api_test_reply = None

    if "api_test_error" not in st.session_state:
        st.session_state.api_test_error = None

    if "api_test_ran" not in st.session_state:
        st.session_state.api_test_ran = False

    if "memory_update_status" not in st.session_state:
        st.session_state.memory_update_status = ""


def get_active_chat() -> Optional[Dict[str, Any]]:
    active_chat_id = st.session_state.get("active_chat_id")
    if not active_chat_id:
        return None
    return st.session_state.chats.get(active_chat_id)


def set_active_chat(chat_id: Optional[str]) -> None:
    st.session_state.active_chat_id = chat_id
    persist_memory_state()


def add_new_chat(make_active: bool = True) -> str:
    chat = create_chat()
    st.session_state.chats[chat["chat_id"]] = save_chat(chat)
    if make_active:
        set_active_chat(chat["chat_id"])
    return chat["chat_id"]


def delete_chat(chat_id: str) -> None:
    st.session_state.chats.pop(chat_id, None)

    file_path = chat_path(chat_id)
    if file_path.exists():
        file_path.unlink()

    if st.session_state.active_chat_id == chat_id:
        remaining_ids = sorted_chat_ids(st.session_state.chats)
        set_active_chat(remaining_ids[0] if remaining_ids else None)


def get_hf_token() -> str:
    try:
        return st.secrets["HF_TOKEN"].strip()
    except Exception:
        return ""


def request_chat_completion(
    messages: List[Dict[str, str]], hf_token: str, max_tokens: int = 512
) -> Tuple[Optional[str], Optional[str]]:
    headers = {"Authorization": f"Bearer {hf_token}"}
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": max_tokens,
    }

    try:
        response = requests.post(API_URL, headers=headers, json=payload, timeout=30)
    except requests.exceptions.Timeout:
        return None, "API request timed out. Please try again."
    except requests.exceptions.RequestException as exc:
        return None, f"Network error: {exc}"

    if not response.ok:
        try:
            error_payload = response.json()
            error_detail = error_payload.get("error") or error_payload.get("message") or str(error_payload)
        except ValueError:
            error_detail = response.text.strip() or "Unknown API error."
        return None, f"API request failed ({response.status_code}): {error_detail}"

    try:
        response_payload = response.json()
        reply = response_payload["choices"][0]["message"]["content"]
        return reply, None
    except (KeyError, IndexError, TypeError, ValueError):
        return None, "The API returned an unexpected response format."


def extract_stream_chunk(event_data: Dict[str, Any]) -> str:
    choices = event_data.get("choices", [])
    if not choices:
        return ""

    choice = choices[0]
    delta = choice.get("delta", {})
    if isinstance(delta, dict) and delta.get("content"):
        return delta["content"]

    message = choice.get("message", {})
    if isinstance(message, dict) and message.get("content"):
        return message["content"]

    return ""


def stream_chat_completion(
    messages: List[Dict[str, str]], hf_token: str
) -> Generator[str, None, None]:
    headers = {"Authorization": f"Bearer {hf_token}"}
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": 512,
        "stream": True,
    }

    try:
        response = requests.post(
            API_URL,
            headers=headers,
            json=payload,
            stream=True,
            timeout=30,
        )
    except requests.exceptions.Timeout:
        yield "⚠️ API request timed out. Please try again."
        return
    except requests.exceptions.RequestException as exc:
        yield f"⚠️ Network error: {exc}"
        return

    if not response.ok:
        try:
            error_payload = response.json()
            error_detail = error_payload.get("error") or error_payload.get("message") or str(error_payload)
        except ValueError:
            error_detail = response.text.strip() or "Unknown API error."
        response.close()
        yield f"⚠️ API request failed ({response.status_code}): {error_detail}"
        return

    received_chunk = False

    try:
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue

            line = raw_line.strip()
            if not line.startswith("data:"):
                continue

            data = line[5:].strip()
            if data == "[DONE]":
                break

            try:
                event_data = json.loads(data)
            except json.JSONDecodeError:
                continue

            chunk_text = extract_stream_chunk(event_data)
            if chunk_text:
                received_chunk = True
                yield chunk_text
                time.sleep(0.02)
    except requests.exceptions.RequestException as exc:
        yield f"\n\n⚠️ Streaming interrupted: {exc}"
    finally:
        response.close()

    if not received_chunk:
        yield "⚠️ No streamed content was returned by the API."


def extract_user_memory(user_message: str, hf_token: str) -> Tuple[Dict[str, Any], Optional[str]]:
    extraction_messages = [
        {
            "role": "system",
            "content": (
                "Extract stable user traits or preferences from the user's message. "
                "Return only a valid JSON object. "
                "Possible keys include name, preferred_language, interests, communication_style, "
                "favorite_topics, dislikes, goals, location, or preferences. "
                "Only include facts clearly stated or strongly implied by the user. "
                "If there is nothing useful to store, return {}."
            ),
        },
        {
            "role": "user",
            "content": f"User message: {user_message}",
        },
    ]

    reply, error = request_chat_completion(extraction_messages, hf_token, max_tokens=200)
    if error:
        return {}, error

    if not reply:
        return {}, None

    return parse_json_object(reply), None


initialize_state()

hf_token = get_hf_token()
token_available = bool(hf_token)

st.title("My AI Chat")
st.caption("Hugging Face Inference Router + Streamlit native chat UI")

if not token_available:
    st.error(
        "Missing Hugging Face token. Add HF_TOKEN to .streamlit/secrets.toml to enable the chat app."
    )
elif not st.session_state.api_test_ran:
    reply, error = request_chat_completion(
        [{"role": "user", "content": "Hello!"}],
        hf_token,
    )
    st.session_state.api_test_reply = reply
    st.session_state.api_test_error = error
    st.session_state.api_test_ran = True

with st.expander("Part A: API connection test", expanded=False):
    st.write("Send a single hardcoded test message to confirm the API connection.")
    test_button_disabled = not token_available
    if st.button("Send test message", disabled=test_button_disabled, use_container_width=True):
        reply, error = request_chat_completion(
            [{"role": "user", "content": "Hello!"}],
            hf_token,
        )
        st.session_state.api_test_reply = reply
        st.session_state.api_test_error = error
        st.session_state.api_test_ran = True

    if st.session_state.api_test_error:
        st.warning(st.session_state.api_test_error)
    elif st.session_state.api_test_reply:
        st.success("Test request completed successfully.")
        st.write(st.session_state.api_test_reply)


with st.sidebar:
    st.header("Chats")
    if st.button("🆕 New Chat", use_container_width=True):
        add_new_chat(make_active=True)
        st.rerun()

    with st.expander("User Memory", expanded=True):
        if st.session_state.user_memory:
            st.json(st.session_state.user_memory)
        else:
            st.caption("No saved user traits yet.")

        if st.button("Clear Memory", use_container_width=True):
            st.session_state.user_memory = {}
            st.session_state.memory_update_status = "Saved memory cleared."
            persist_memory_state()
            st.rerun()

        if st.session_state.memory_update_status:
            st.caption(st.session_state.memory_update_status)

    sidebar_chat_ids = sorted_chat_ids(st.session_state.chats)
    if not sidebar_chat_ids:
        st.info("No chats yet. Click New Chat to start.")

    for chat_id in sidebar_chat_ids:
        chat = st.session_state.chats[chat_id]
        button_type = "primary" if chat_id == st.session_state.active_chat_id else "secondary"
        row = st.container()
        title_col, delete_col = row.columns([5, 1])

        with title_col:
            if st.button(
                chat["title"],
                key=f"open_chat_{chat_id}",
                type=button_type,
                use_container_width=True,
            ):
                set_active_chat(chat_id)
                st.rerun()
            st.caption(format_timestamp(chat["updated_at"]))

        with delete_col:
            if st.button("✕", key=f"delete_chat_{chat_id}", help="Delete chat"):
                delete_chat(chat_id)
                st.rerun()


active_chat = get_active_chat()

if active_chat:
    st.subheader(active_chat["title"])
    st.caption(f"Last updated: {format_timestamp(active_chat['updated_at'])}")

    for message in active_chat["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
else:
    st.info("No active chat selected. Create a new chat or send a message to start one.")


user_prompt = st.chat_input(
    "Type your message here...",
    disabled=not token_available,
)

if user_prompt:
    if active_chat is None:
        new_chat_id = add_new_chat(make_active=True)
        active_chat = st.session_state.chats[new_chat_id]

    active_chat["messages"].append({"role": "user", "content": user_prompt})
    st.session_state.chats[active_chat["chat_id"]] = save_chat(active_chat)

    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        assistant_message = st.write_stream(
            stream_chat_completion(
                build_model_messages(active_chat["messages"], st.session_state.user_memory),
                hf_token,
            )
        )

    if not isinstance(assistant_message, str):
        assistant_message = str(assistant_message)
    if not assistant_message.strip():
        assistant_message = "No response received."

    active_chat["messages"].append({"role": "assistant", "content": assistant_message})

    extracted_memory, memory_error = extract_user_memory(user_prompt, hf_token)
    if extracted_memory:
        st.session_state.user_memory = merge_memory(st.session_state.user_memory, extracted_memory)
        st.session_state.memory_update_status = "User memory updated from the latest message."
    elif memory_error:
        st.session_state.memory_update_status = f"Memory extraction error: {memory_error}"
    else:
        st.session_state.memory_update_status = "No new user memory found in the latest message."

    st.session_state.chats[active_chat["chat_id"]] = save_chat(active_chat)
    set_active_chat(active_chat["chat_id"])
    st.rerun()
