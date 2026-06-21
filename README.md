# Medical Chatbot

An AI medical assistant that answers your health questions using a curated knowledge base of real doctor responses, augmented with live web search. Runs locally on your machine in a web browser.

> ⚕️ **Important:** This is an AI assistant, not a doctor. It can help you understand symptoms, conditions, and treatments in general terms, but it cannot diagnose you and should never replace a qualified medical professional. Always consult a doctor before making medical decisions.

---

## What it does

- Answers medical and health-related questions in plain language
- Draws on a knowledge base of real doctor Q&A *and* current web information
- Remembers context within a conversation so you can ask follow-up questions naturally
- Lets you block topics you'd rather not discuss
- Politely declines non-medical questions
- Always reminds you to consult a doctor for real decisions

---

## Screenshots

### Main chat interface
![Main UI](screenshots/main-ui.png)

### Asking follow-up questions
![Multi-turn](screenshots/multi-turn.png)

### Blocking topics you don't want to discuss
![Blacklist](screenshots/blacklist.png)

### Non-medical questions are declined
![Non-medical refusal](screenshots/non-medical.png)

---

## How it works

```
┌──────────────────────┐       ┌──────────────────────┐
│   User question      │──────▶│   ChatManager.ask()  │
└──────────────────────┘       └──────────┬───────────┘
                                          │
                  ┌───────────────────────┼───────────────────────┐
                  ▼                       ▼                       ▼
        ┌───────────────────┐   ┌───────────────────┐   ┌───────────────────┐
        │ Blacklist filter  │   │ Topic classifier  │   │ Retrieval (both)  │
        │ (input + output)  │   │ (medical or not)  │   │ Chroma + Tavily   │
        └───────────────────┘   └───────────────────┘   └─────────┬─────────┘
                                                                  │
                                                                  ▼
                                                       ┌────────────────────┐
                                                       │ Synthesis LLM call │
                                                       │ (gemini-2.5-flash) │
                                                       └─────────┬──────────┘
                                                                 │
                                                                 ▼
                                                       ┌────────────────────┐
                                                       │   Answer + history │
                                                       └────────────────────┘
```

Every question goes through three checks before the model answers: a topic blacklist (so you don't see content you've asked to avoid), a medical classifier (so off-topic questions are declined cleanly), and parallel retrieval from both the local knowledge base and the live web. The final answer is synthesized from both sources by Gemini 2.5 Flash, with explicit instructions to flag any disagreements between sources.

---

## Installation

You'll need:
- A computer running macOS, Linux, or Windows
- Python 3.10 or newer ([download here](https://www.python.org/downloads/))
- A Google AI Studio API key with billing enabled
- A free Tavily API key

### 1. Get the project files

Download or clone this project to a folder on your computer.

### 2. Install dependencies

Open a terminal, navigate to the project folder, and run:

```bash
python -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate            # Windows

pip install --upgrade pip
pip install langchain langchain-community langchain-google-genai \
            chromadb tavily-python python-dotenv pandas gradio
```

### 3. Get your API keys

- **Google API key:** sign up at [aistudio.google.com](https://aistudio.google.com), click "Get API key" in the sidebar. Enable billing — the free tier won't let you finish embedding the dataset.
- **Tavily API key:** sign up at [tavily.com](https://tavily.com). The free tier is enough.

### 4. Add your API keys

Create a file named `.env` in the project folder containing:

```
GOOGLE_API_KEY=your-google-api-key-here
TAVILY_API_KEY=your-tavily-api-key-here
```

### 5. You're ready

---

## Running

Open a terminal in the project folder and run:

```bash
python app.py
```

Your browser will open automatically. If it doesn't, copy the URL the terminal prints (usually `http://127.0.0.1:7860`) and paste it into your browser.

**First run:** the app spends a few minutes preparing its knowledge base by generating embeddings for each doctor Q&A. To stay under Google's API rate limits, embeddings are sent in batches of 500 with short pauses between batches — total time is around 2 minutes for the default 2,000-row dataset. This only happens once.

**Subsequent runs:** start in seconds. When asked whether to recreate the knowledge base, just press Enter — the default is "no", which is what you want.

To stop the app, press `Ctrl+C` in the terminal.

---

## How to use it

Just type your question and press Enter (or click **Send**). The assistant will answer based on its knowledge base and any relevant information from the web.

### Things you can do

| Type this in the chat | What happens |
|---|---|
| Any health or medical question | You get an answer |
| `don't talk about X` | Adds X to a list of topics you don't want discussed |
| `unblock X` | Removes X from the blocked list |
| Click 🗑️ **Clear conversation** | Erases the conversation and starts fresh |

### Example questions

- *"What are the symptoms of hypothyroidism?"*
- *"What does abutment of the nerve root mean?"*
- *"What is the recommended daily intake of vitamin D?"*
- *"I get acne on my forehead — what could be causing it?"*
- *"Does combat-related PTSD affect sleep?"*

### Asking follow-up questions

The assistant remembers the current conversation. You can ask:

> *"What are the symptoms of hypothyroidism?"*
> (assistant answers)
> *"What about treatment options?"*

It will understand you're still asking about hypothyroidism — no need to repeat the topic.

---

## What it won't do

- Diagnose you or replace a doctor's visit
- Discuss non-medical topics (politics, sports, entertainment, etc.)
- Discuss topics you've blocked with `don't talk about X`
- Remember conversations after you close it — each session starts fresh

---

## Project structure

```
medical-rag-agent/
├── medical_chatbot.py      # ChatManager class — the agent
├── app.py                  # Gradio web UI
├── ai-medical-chatbot-trimmed.csv  # Source dataset (Q&A pairs, ~98MB trimmed version)
├── .env                    # API keys (you create this)
├── README.md
├── chroma_medical_db/      # Vector store (generated on first run)
└── screenshots/            # Images used in this README
```

`medical_chatbot.py` contains all the logic — the `ChatManager` class, the constants you can tune at the top of the file, and a small CLI that lets you talk to the bot from the terminal if you don't want the browser UI. `app.py` is a thin Gradio wrapper that imports `ChatManager` and renders it as a web interface.

---

## Known limitations

- **Single user at a time.** The app keeps one conversation history shared across everyone who opens the URL. Fine for a personal tool; not suitable for multi-user deployment without modification.
- **Follow-up retrieval can be weaker than the answer suggests.** The chatbot tracks conversation history and the LLM uses it when generating an answer, but the knowledge-base lookup still uses the raw user question. A question like *"what about in children?"* may retrieve poorly even though the final answer reads coherently.
- **The non-medical filter can be bypassed.** A clever user could phrase an off-topic question to look medical and get past the classifier. The synthesis prompt is a secondary defense but is not airtight.
- **No streaming.** Answers appear all at once when the model finishes, not token-by-token. Expect a 2–5 second wait per response.
- **No cross-session memory.** The bot doesn't remember anything from previous launches. Each `python app.py` starts a clean slate.
- **Light mode only.** The UI is designed for a light background; it doesn't adapt to OS dark-mode settings.

---

## Privacy

This app runs entirely on your computer. Your conversations are not sent to anyone except:

- **Google** — to generate answers (your questions, the conversation history, and retrieved knowledge-base content)
- **Tavily** — to fetch web search results (your questions are sent as search queries)

Nothing is logged or stored beyond the current chat session. Closing the app erases the conversation.

---

## License

MIT
