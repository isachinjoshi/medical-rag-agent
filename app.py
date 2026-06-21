"""
Gradio UI for the Medical Chatbot.
Run: python app.py
"""

import os
from dotenv import load_dotenv
import gradio as gr

from medical_chatbot import ChatManager, REQUIRED_ENV_KEYS


# ============================================================
# UI CONSTANTS
# ============================================================
APP_TITLE       = "🩺 Medical Chatbot"
APP_DESCRIPTION = (
    "A medical Q&A assistant powered by a knowledge base of doctor responses, "
    "augmented with web search. Ask any health-related question.\n\n"
    "**Tips:** type *\"don't talk about X\"* to block a topic, "
    "*\"unblock X\"* to allow it again. "
    "Always consult a qualified doctor for real medical decisions."
)
EXAMPLE_PROMPTS = [
    "What are the symptoms of hypothyroidism?",
    "What does abutment of the nerve root mean?",
    "What is the recommended daily intake of vitamin D?",
    "I get acne on my forehead — what could be causing it?",
    "Does combat-related PTSD affect sleep?",
]
SERVER_PORT     = 7860
SHARE_PUBLICLY  = False


# ============================================================
# STARTUP
# ============================================================
load_dotenv()
missing = [k for k in REQUIRED_ENV_KEYS if not os.getenv(k)]
if missing:
    raise EnvironmentError(
        f"Missing required environment variable(s): {', '.join(missing)}. "
        f"Please add them to your .env file."
    )
print("API keys loaded successfully from .env")

bot = ChatManager(rebuild_store=False)


# ============================================================
# CHAT HANDLERS
# ============================================================
def respond(message: str) -> str:
    if not message or not message.strip():
        return "Please type a question."
    try:
        return bot.ask(message)
    except Exception as e:
        return f"Sorry, something went wrong: {e}"


def clear_conversation():
    bot.reset_history()
    return [], ""


def user_then_bot(user_message: str, history: list):
    if not user_message or not user_message.strip():
        yield history, ""
        return

    history = history + [{"role": "user", "content": user_message}]
    yield history, ""

    bot_reply = respond(user_message)
    history = history + [{"role": "assistant", "content": bot_reply}]
    yield history, ""


# ============================================================
# THEME
# ============================================================
custom_theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.cyan,
    secondary_hue=gr.themes.colors.yellow,
    neutral_hue=gr.themes.colors.slate,
    font=[
        gr.themes.GoogleFont("Inter"),
        "ui-sans-serif",
        "system-ui",
        "sans-serif",
    ],
).set(
    body_background_fill="#fafbfc",
    background_fill_primary="#ffffff",
    background_fill_secondary="#f5f9fc",
    block_background_fill="#ffffff",
    block_border_width="1px",
    block_border_color="#e6eef3",
    block_radius="14px",
    block_shadow="0 2px 12px rgba(34, 184, 230, 0.06)",
    button_primary_background_fill="linear-gradient(135deg, #22b8e6 0%, #1ea7c5 100%)",
    button_primary_background_fill_hover="linear-gradient(135deg, #1ea7c5 0%, #1995b0 100%)",
    button_primary_text_color="#ffffff",
    button_primary_shadow="0 4px 14px rgba(34, 184, 230, 0.3)",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_hover="#f5f9fc",
    button_secondary_text_color="#1ea7c5",
    button_secondary_border_color="#d6f1f9",
    input_background_fill="#ffffff",
    input_border_color="#e6eef3",
    input_border_color_focus="#22b8e6",
    input_shadow_focus="0 0 0 3px rgba(34, 184, 230, 0.15)",
    input_radius="12px",
    button_large_radius="999px",
    button_small_radius="999px",
)


# ============================================================
# CSS  (forces light mode + custom styling)
# ============================================================
custom_css = """
:root, .dark {
    --body-background-fill: #fafbfc !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #f5f9fc !important;
    --block-background-fill: #ffffff !important;
    --block-border-color: #e6eef3 !important;
    --body-text-color: #2c3e50 !important;
    --body-text-color-subdued: #5a6c7d !important;
    --color-accent: #22b8e6 !important;
    --color-accent-soft: #d6f1f9 !important;
    --input-background-fill: #ffffff !important;
    --input-border-color: #e6eef3 !important;
}

.gradio-container, body, html {
    background: #fafbfc !important;
    color: #2c3e50 !important;
}

.gradio-container {
    max-width: 980px !important;
    margin: 0 auto !important;
    padding: 24px !important;
}

.gradio-container h1 {
    color: #2c3e50 !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    margin-bottom: 8px !important;
}
.gradio-container .markdown,
.gradio-container .markdown p,
.gradio-container .markdown strong {
    color: #2c3e50 !important;
    line-height: 1.6;
}

.chatbot, .chatbot-container, [data-testid="chatbot"] {
    background: #ffffff !important;
    border: 1px solid #e6eef3 !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 24px rgba(34, 184, 230, 0.08) !important;
}

.message.user, [data-testid="user"], .user-row .message {
    background: linear-gradient(135deg, #22b8e6 0%, #1ea7c5 100%) !important;
    color: #ffffff !important;
    border-radius: 18px 18px 4px 18px !important;
    box-shadow: 0 2px 10px rgba(34, 184, 230, 0.25) !important;
    border: none !important;
}
.message.user *, [data-testid="user"] * {
    color: #ffffff !important;
}

.message.bot, [data-testid="bot"], .bot-row .message {
    background: #ffffff !important;
    color: #2c3e50 !important;
    border: 1px solid #e6eef3 !important;
    border-radius: 18px 18px 18px 4px !important;
    box-shadow: 0 1px 4px rgba(34, 184, 230, 0.05) !important;
}
.message.bot *, [data-testid="bot"] * {
    color: #2c3e50 !important;
}

button.primary, .primary {
    background: linear-gradient(135deg, #22b8e6 0%, #1ea7c5 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    padding: 12px 28px !important;
    box-shadow: 0 4px 14px rgba(34, 184, 230, 0.3) !important;
    transition: all 0.2s ease !important;
}
button.primary:hover, .primary:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(34, 184, 230, 0.4) !important;
}

button.secondary, .secondary {
    background: linear-gradient(135deg, #fdd647 0%, #f7c93b 100%) !important;
    color: #2c3e50 !important;
    border: none !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    padding: 8px 20px !important;
    max-width: 240px !important;
    box-shadow: 0 3px 10px rgba(253, 214, 71, 0.35) !important;
    transition: all 0.2s ease !important;
}
button.secondary:hover, .secondary:hover {
    transform: translateY(-1px);
    box-shadow: 0 5px 16px rgba(253, 214, 71, 0.5) !important;
    background: linear-gradient(135deg, #fcd133 0%, #f5c020 100%) !important;
}

textarea, input[type="text"] {
    background: #ffffff !important;
    color: #2c3e50 !important;
    border-radius: 12px !important;
    border: 1px solid #e6eef3 !important;
    transition: all 0.2s ease !important;
}
textarea::placeholder, input[type="text"]::placeholder {
    color: #94a3b8 !important;
}

.examples-table button, .gr-sample-btn {
    background: #d6f1f9 !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 8px 18px !important;
    color: #1ea7c5 !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}
.examples-table button:hover, .gr-sample-btn:hover {
    background: #c5e9f4 !important;
    transform: translateY(-1px);
    box-shadow: 0 2px 8px rgba(34, 184, 230, 0.2) !important;
}

/* Hide per-message action buttons (copy/share/edit/delete) */
.message-buttons,
.chatbot button[aria-label*="Copy"],
.chatbot button[aria-label*="copy"],
.chatbot button[aria-label*="Share"],
.chatbot button[aria-label*="share"],
.chatbot button[aria-label*="Edit"],
.chatbot button[aria-label*="edit"],
.chatbot button[aria-label*="Delete"],
.chatbot button[aria-label*="delete"],
.chatbot .icon-button,
[data-testid="chatbot"] .message + button,
.message > button {
    display: none !important;
}

/* Hide the chatbot block's top-right icon panel.
   The wrapper holds three buttons: share, clear, and copy-conversation.
   Hiding the wrapper kills all of them in one shot and removes the
   empty container space they occupied. */
.icon-button-wrapper.top-panel {
    display: none !important;
}

footer {
    opacity: 0.4;
}
"""


# ============================================================
# LAYOUT
# ============================================================
with gr.Blocks(title=APP_TITLE, theme=custom_theme, css=custom_css) as demo:
    gr.Markdown(f"# {APP_TITLE}")
    gr.Markdown(APP_DESCRIPTION)

    chatbot_panel = gr.Chatbot(
        height=480,
        show_label=False,
    )

    with gr.Row():
        msg_input = gr.Textbox(
            placeholder="Ask a medical question...",
            lines=2,
            scale=4,
            autofocus=True,
            show_label=False,
        )
        send_btn = gr.Button("Send", variant="primary", scale=1, size="lg")

    with gr.Row():
        clear_btn = gr.Button(
            "🗑️ Clear conversation",
            variant="secondary",
            size="sm",
            scale=0,
            min_width=200,
        )

    gr.Examples(
        examples=EXAMPLE_PROMPTS,
        inputs=msg_input,
        label="💡 Example questions",
    )

    send_btn.click(
        user_then_bot,
        inputs=[msg_input, chatbot_panel],
        outputs=[chatbot_panel, msg_input],
    )
    msg_input.submit(
        user_then_bot,
        inputs=[msg_input, chatbot_panel],
        outputs=[chatbot_panel, msg_input],
    )
    clear_btn.click(
        clear_conversation,
        outputs=[chatbot_panel, msg_input],
    )


# ============================================================
# LAUNCH
# ============================================================
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=SERVER_PORT,
        share=SHARE_PUBLICLY,
        show_error=True,
        inbrowser=True,
    )
