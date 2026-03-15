### Task: Task 1A - Page Setup & API Connection
**Prompt:** "Help me update my Week 10 Streamlit app so it uses `st.set_page_config`, loads `HF_TOKEN` from `.streamlit/secrets.toml`, sends a hardcoded `Hello!` test message to the Hugging Face Inference Router, displays the reply in the app, and handles missing or invalid tokens without crashing."
**AI Suggestion:** The AI suggested using `st.set_page_config(page_title="My AI Chat", layout="wide")`, reading the token with `st.secrets["HF_TOKEN"]`, adding clear error handling for missing secrets, and creating a test API request to the Hugging Face chat completions endpoint that displays either the model response or a user-friendly error message.
**My Modifications & Reflections:** I added the page config, kept the token out of the source code, and made the app show a clear error if the token is missing. I also set the app to automatically run the hardcoded test message when the page loads with a valid token, while keeping a manual retest button in the interface.

### Task: Task 1B - Multi-Turn Conversation UI
**Prompt:** "Help me turn the Week 10 app into a real multi-turn chat interface using Streamlit's native chat UI, with `st.chat_message`, `st.chat_input`, and full conversation history stored in `st.session_state` and sent with every API request."
**AI Suggestion:** The AI suggested storing all messages in session state, rendering them with `st.chat_message(...)`, collecting input through `st.chat_input(...)`, and sending the full history back to the API each time so the model can remember previous context.
**My Modifications & Reflections:** I used Streamlit's built-in chat components instead of custom HTML/CSS chat bubbles. The conversation history now persists during the session and is reused for later requests so the chatbot can respond with context.

### Task: Task 1C - Chat Management
**Prompt:** "Help me add chat management to the Streamlit sidebar so users can create a new chat, switch between chats, highlight the active chat, and delete chats with a ✕ button."
**AI Suggestion:** The AI suggested storing multiple chat records in session state, showing them in the sidebar with buttons, using a different button style for the active chat, and adding a delete button that removes the selected chat and switches to another one if needed.
**My Modifications & Reflections:** I added a New Chat button, sidebar navigation, timestamps, active-chat highlighting, and delete controls. I also handled the case where the active chat is deleted so the app still behaves correctly.

### Task: Task 1D - Chat Persistence
**Prompt:** "Help me save each chat as a separate JSON file in `chats/`, load all saved chats on startup, support generated chat titles, and delete the JSON file when a chat is removed."
**AI Suggestion:** The AI suggested saving each chat with a chat ID, title, timestamps, and full message history, loading all JSON files from `chats/` during startup, and removing the corresponding file from disk when the user deletes a chat.
**My Modifications & Reflections:** I implemented JSON-based persistence for every chat and automatic loading on startup. I also generate titles from the first user message when possible, so the sidebar is easier to navigate.

### Task: Task 2 - Response Streaming
**Prompt:** "Update the Week 10 chat app so the assistant reply streams token-by-token using the Hugging Face Inference Router with `stream=True`, displays incrementally in Streamlit, and saves the final streamed response to chat history."
**AI Suggestion:** The AI suggested adding a streaming request function that sends `stream=True` in both the payload and `requests.post(...)`, parsing server-sent event `data:` lines, extracting incremental text from each chunk, adding a tiny delay so streaming is visibly incremental, rendering the reply with `st.write_stream()`, and then saving the complete returned text into the current chat's JSON history.
**My Modifications & Reflections:** I replaced the normal assistant reply flow with streamed output in the chat area and kept the API test section separate. I also added a short delay so the streaming effect is easier to see with a small model. After the stream finishes, the full combined response is still appended to the conversation and saved to disk.

### Task: Task 3 - User Memory
**Prompt:** "Update the app for Task 3 so it extracts user preferences or personal traits after each assistant response, stores them in `memory.json`, shows them in the Streamlit sidebar with a reset control, and injects saved memory into future prompts so replies are personalized."
**AI Suggestion:** The AI suggested storing app state in `memory.json` with a `user_memory` object, making a second lightweight API call after each chat reply to extract JSON memory from the latest user message, merging new facts into saved memory, displaying that memory inside a sidebar expander, adding a clear-memory button, and prepending a system prompt containing the saved memory to future chat requests.
**My Modifications & Reflections:** I added a second API call for memory extraction, merged new traits into persistent memory, and showed the saved traits in the sidebar. I also added a clear button so memory can be reset easily. Future responses now use a system prompt with the stored memory, which should make the chatbot feel more personalized across chats and app restarts.
