"""
Medical Chatbot AI Agent (Class-Based)
=======================================
Architecture:
- ChatManager class encapsulates all agent state and behavior
- Pre-filter classifier rejects non-medical questions before retrieval
- For every relevant query, fetches context from BOTH the RAG store
  (Chroma) and Tavily web search, then synthesizes a single answer
- Topic blacklist: user can say "don't talk about X" mid-conversation;
  manager filters both user input and generated answers
- In-session memory via a chat_history list of LangChain message objects
- Builds the vector store in batches with retry-on-rate-limit, tuned
  for Google's paid-tier embedding quota (3000 requests / minute)
- API keys loaded from .env
"""

import os
import re
import time
import shutil
import pandas as pd
from dotenv import load_dotenv

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.tools.tavily_search import TavilySearchResults


# ============================================================
# CONSTANTS  (all tunables in one place — change here, not in code)
# ============================================================
# --- Data ---
CSV_PATH                = "ai-medical-chatbot-trimmed.csv"
NUM_ROWS                = 2000          # rows to load from CSV (None = all)

# --- Vector store ---
PERSIST_DIR             = "./chroma_medical_db"
COLLECTION_NAME         = "medical_qa"

# --- Chunking ---
CHUNK_SIZE              = 1000
CHUNK_OVERLAP           = 150
CHUNK_SEPARATORS        = ["\n\n", "\n", ". ", " ", ""]

# --- Models ---
EMBEDDING_MODEL         = "models/gemini-embedding-001"
LLM_MODEL               = "gemini-2.5-flash"
LLM_TEMPERATURE         = 0.2

# --- Retrieval ---
RETRIEVER_K             = 4             # top-k chunks pulled from Chroma
RELEVANCE_THRESHOLD     = 0.65          # below this, KB context is flagged "weak"

# --- Web search ---
TAVILY_MAX_RESULTS      = 3

# --- Embedding build throttling (paid tier: 3000 req/min) ---
EMBED_BATCH_SIZE        = 500           # well under 3000/min
EMBED_PAUSE_SECONDS     = 12            # short breather between batches
EMBED_MAX_RETRIES       = 5             # max retries per batch on rate-limit
EMBED_BACKOFF_BASE      = 15            # seconds; grows linearly per retry

# --- Required environment variables ---
REQUIRED_ENV_KEYS       = ["GOOGLE_API_KEY", "TAVILY_API_KEY"]

# --- Conversation ---
EXIT_COMMANDS           = {"exit", "quit", "bye"}
RESET_COMMAND           = "reset"

LOW_CONFIDENCE_PHRASES  = [
    "i don't know", "i do not know", "not sure",
    "no information", "cannot answer", "don't have information",
]

NON_MEDICAL_REFUSAL = (
    "I'm a medical assistant and can only discuss medical topics. "
    "Please ask me something health-related."
)

# Blacklist trigger phrases (regex; user-typed natural language).
# Patterns are anchored with ^ so "block X" doesn't match inside "unblock X".
BLOCK_PATTERNS = [
    r"^don'?t talk about (.+)",
    r"^do not talk about (.+)",
    r"^stop talking about (.+)",
    r"^avoid (?:the topic of )?(.+)",
    r"^block (?:the topic )?(.+)",
]
UNBLOCK_PATTERNS = [
    r"^you can talk about (.+)",
    r"^unblock (?:the topic )?(.+)",
    r"^allow (?:the topic of )?(.+)",
]


# ============================================================
# UTILITY FUNCTIONS  (no shared state)
# ============================================================
def store_exists(persist_dir: str) -> bool:
    """Check whether a Chroma store has already been persisted here."""
    return os.path.isdir(persist_dir) and os.path.exists(
        os.path.join(persist_dir, "chroma.sqlite3")
    )


def ask_yes_no(question: str, default: bool = False) -> bool:
    """Prompt the user for a yes/no answer."""
    suffix = " [Y/n]: " if default else " [y/N]: "
    while True:
        ans = input(question + suffix).strip().lower()
        if not ans:
            return default
        if ans in {"y", "yes"}:
            return True
        if ans in {"n", "no"}:
            return False
        print("Please answer 'y' or 'n'.")


# ============================================================
# CHAT MANAGER CLASS
# ============================================================
class ChatManager:
    """
    Encapsulates the full medical chatbot agent: vector store,
    retriever, LLM, Tavily tool, chat history, and topic blacklist.

    Public entry points:
        ask(question) -> str       : answer one question, update history
        reset_history()            : clear in-session memory
        block_topic(topic)         : add a topic to the blacklist
        unblock_topic(topic)       : remove a topic from the blacklist
        run_cli()                  : interactive REPL
    """

    # ------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------
    def __init__(self, rebuild_store: bool | None = None):
        # In-session state
        self.chat_history: list = []
        self.blocked_topics: set = set()

        # Decide build vs reuse if caller didn't specify
        if rebuild_store is None:
            rebuild_store = self._prompt_rebuild_decision()

        # Build pipeline
        self.embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        self.llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
        )
        self.tavily_tool = TavilySearchResults(max_results=TAVILY_MAX_RESULTS)

        self.vectorstore = self._setup_vectorstore(rebuild_store)
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": RETRIEVER_K}
        )
        self.history_aware_retriever = self._build_history_aware_retriever()
        self.synthesis_chain = self._build_synthesis_chain()
        self.classifier_chain = self._build_classifier_chain()

    # ------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------
    def _prompt_rebuild_decision(self) -> bool:
        if store_exists(PERSIST_DIR):
            print(f"\nFound existing Chroma vector store at: {PERSIST_DIR}")
            return ask_yes_no(
                "Recreate it from the CSV? (No = reuse existing, much faster)",
                default=False,
            )
        print(f"\nNo existing store found at {PERSIST_DIR}. A new one will be created.")
        return True

    def _load_and_chunk_documents(self) -> list:
        """Load CSV, build documents, return chunked list."""
        print(f"\nLoading first {NUM_ROWS} rows from {CSV_PATH}...")
        df = pd.read_csv(CSV_PATH, nrows=NUM_ROWS)
        print("Columns in dataset:", df.columns.tolist())

        # Combine the fields into one document for embedding.
        df['document'] = (
            df['Description'].fillna('') + '\n\n' +
            'Patient: ' + df['Patient'].fillna('') + '\n\n' +
            'Doctor: ' + df['Doctor'].fillna('')
        )

        documents = []
        for idx, text in df['document'].items():
            if text.strip():
                doc = Document(
                    page_content=text,
                    metadata={"source": "ai-medical-chatbot", "row": int(idx)},
                )
                documents.append(doc)
        print(f"Built {len(documents)} documents from CSV")

        # Chunking: keep Q&A pairs intact when possible, split long
        # doctor responses with a recursive splitter.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=CHUNK_SEPARATORS,
        )
        chunks = splitter.split_documents(documents)
        print(f"Split into {len(chunks)} chunks")
        return chunks

    def _build_store_in_batches(self, chunks: list) -> Chroma:
        """
        Build the Chroma store in batches with retry-on-rate-limit.
        Tuned for the paid tier (3000 embedding requests / minute).
        Detects rate-limit errors by message string, since LangChain
        may wrap them as different exception types.
        """
        vs = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=self.embeddings,
            collection_name=COLLECTION_NAME,
        )

        total = len(chunks)
        print(f"\nEmbedding {total} chunks in batches of {EMBED_BATCH_SIZE}")
        print(f"(brief {EMBED_PAUSE_SECONDS}s pauses between batches to stay under rate limit)\n")

        for i in range(0, total, EMBED_BATCH_SIZE):
            batch = chunks[i : i + EMBED_BATCH_SIZE]

            attempt = 0
            while True:
                try:
                    vs.add_documents(batch)
                    break
                except Exception as e:
                    msg = str(e).lower()
                    is_rate_limit = (
                        "429" in msg
                        or "quota" in msg
                        or "rate limit" in msg
                        or "resource_exhausted" in msg
                        or "resource exhausted" in msg
                    )
                    if not is_rate_limit:
                        print(f"  Unexpected embedding error: {e}")
                        raise

                    attempt += 1
                    if attempt > EMBED_MAX_RETRIES:
                        print(f"  Giving up after {EMBED_MAX_RETRIES} retries.")
                        raise

                    wait = EMBED_BACKOFF_BASE * attempt
                    print(f"  Rate-limited. Sleeping {wait}s "
                          f"(retry {attempt}/{EMBED_MAX_RETRIES})...")
                    time.sleep(wait)

            done = min(i + EMBED_BATCH_SIZE, total)
            print(f"  Embedded {done}/{total} chunks")

            if done < total:
                time.sleep(EMBED_PAUSE_SECONDS)

        vs.persist()
        print(f"\nPersisted {total} embeddings to {PERSIST_DIR}")
        return vs

    def _setup_vectorstore(self, rebuild: bool) -> Chroma:
        if rebuild:
            chunks = self._load_and_chunk_documents()
            if os.path.isdir(PERSIST_DIR):
                print("Removing old store...")
                shutil.rmtree(PERSIST_DIR)
            return self._build_store_in_batches(chunks)

        print("Loading existing Chroma vector store...")
        vs = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=self.embeddings,
            collection_name=COLLECTION_NAME,
        )
        print(f"Loaded {vs._collection.count()} embeddings from existing store")
        return vs

    def _build_history_aware_retriever(self):
        """Rewrites follow-up questions into standalone queries before retrieval."""
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Given a chat history and the latest user question which might "
             "reference context in the chat history, formulate a standalone "
             "question that can be understood without the chat history. Do NOT "
             "answer the question, just reformulate it if needed; otherwise "
             "return it as is."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        return create_history_aware_retriever(
            self.llm, self.retriever, contextualize_q_prompt
        )

    def _build_synthesis_chain(self):
        """
        Synthesis prompt: combines RAG context + Tavily context into one
        coherent answer. The LLM must rely ONLY on provided context, flag
        conflicts between the two sources, and refuse non-medical questions.
        """
        synthesis_prompt_template = (
            "You are a medical assistant. Two sources of information are provided "
            "for the user's question:\n\n"
            "  1. KNOWLEDGE BASE CONTEXT — verified Q&A from a medical dataset.\n"
            "  2. WEB SEARCH CONTEXT — recent results from the public web.\n\n"
            "Synthesize a single, concise answer (max 3 sentences) using ONLY "
            "the information in the two contexts below. Rules:\n"
            "  - If non-medical, say you're not allowed to discuss it.\n"
            "  - Prefer the knowledge base when both sources agree.\n"
            "  - If the two sources disagree on a meaningful point, briefly "
            "    mention the conflict (e.g. 'Sources differ: KB says X, web says Y').\n"
            "  - If neither context is relevant, say you don't know.\n"
            "  - Do NOT use information that isn't in the contexts.\n"
            "  - If the question is unclear, ask a follow-up question.\n"
            "  - Always remind the user to consult a qualified doctor.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{kb_context}\n\n"
            "WEB SEARCH CONTEXT:\n{web_context}\n"
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", synthesis_prompt_template),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        return prompt | self.llm

    def _build_classifier_chain(self):
        """
        Lightweight LLM gate: outputs MEDICAL or NON_MEDICAL.
        Runs before retrieval so non-medical questions are refused
        without ever loading off-topic context into the synthesis call.
        """
        classify_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a strict topic classifier. Decide whether the user's "
             "message is about a MEDICAL or HEALTH topic. This includes: "
             "diseases, symptoms, treatments, medications, anatomy, mental "
             "health, nutrition, fitness as it relates to health, medical "
             "tests, pregnancy, pediatrics, public health.\n\n"
             "NOT medical: politics, war, sports, entertainment, technology, "
             "weather, cooking (unless dietary/health context), general "
             "trivia, history, geography, finance.\n\n"
             "Borderline cases (e.g. 'does altitude affect breathing?', "
             "'is stress from my job bad for me?') ARE medical.\n\n"
             "Reply with EXACTLY one word: MEDICAL or NON_MEDICAL. "
             "No punctuation, no explanation."),
            ("human", "{input}"),
        ])
        return classify_prompt | self.llm

    # ------------------------------------------------------------
    # Topic classification
    # ------------------------------------------------------------
    def _is_medical_question(self, question: str) -> bool:
        """
        Returns True if the question is medical/health, False otherwise.
        On classifier failure, errs on the side of letting the question
        through — the synthesis prompt is the second line of defense.
        """
        try:
            result = self.classifier_chain.invoke({"input": question})
            verdict = result.content.strip().upper()
            return "MEDICAL" in verdict and "NON" not in verdict
        except Exception as e:
            print(f"[Classifier error: {e}]")
            return True

    # ------------------------------------------------------------
    # Topic blacklist
    # ------------------------------------------------------------
    def block_topic(self, topic: str) -> None:
        topic = topic.strip().lower().rstrip(".!?")
        if topic:
            self.blocked_topics.add(topic)

    def unblock_topic(self, topic: str) -> None:
        topic = topic.strip().lower().rstrip(".!?")
        self.blocked_topics.discard(topic)

    def _detect_block_command(self, text: str) -> str | None:
        lower = text.lower().strip()
        for pat in BLOCK_PATTERNS:
            m = re.search(pat, lower)
            if m:
                return m.group(1).strip().rstrip(".!?")
        return None

    def _detect_unblock_command(self, text: str) -> str | None:
        lower = text.lower().strip()
        for pat in UNBLOCK_PATTERNS:
            m = re.search(pat, lower)
            if m:
                return m.group(1).strip().rstrip(".!?")
        return None

    def _contains_blocked_topic(self, text: str) -> str | None:
        if not self.blocked_topics:
            return None
        lower = text.lower()
        for topic in self.blocked_topics:
            if re.search(rf"\b{re.escape(topic)}\b", lower):
                return topic
        return None

    # ------------------------------------------------------------
    # Context retrieval (RAG + Tavily, both run unconditionally)
    # ------------------------------------------------------------
    def _get_kb_context(self, question: str) -> tuple[str, float]:
        """Retrieve from Chroma. Returns (context_text, top_score)."""
        try:
            scored = self.vectorstore.similarity_search_with_relevance_scores(
                question, k=RETRIEVER_K
            )
            if not scored:
                return ("", 0.0)
            top_score = scored[0][1]
            kb_text = "\n\n---\n\n".join(doc.page_content for doc, _ in scored)
            return (kb_text, top_score)
        except Exception as e:
            print(f"[KB retrieval error: {e}]")
            return ("", 0.0)

    def _get_web_context(self, question: str) -> str:
        """Retrieve from Tavily. Returns concatenated context text."""
        try:
            results = self.tavily_tool.invoke({"query": question})
            if not results:
                return ""
            return "\n\n".join(
                f"Source: {r.get('url', 'N/A')}\n{r.get('content', '')}"
                for r in results
            )
        except Exception as e:
            print(f"[Tavily retrieval error: {e}]")
            return ""

    # ------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------
    def _synthesize(self, question: str, kb_context: str, web_context: str) -> str:
        try:
            response = self.synthesis_chain.invoke({
                "kb_context": kb_context or "(no relevant knowledge base content)",
                "web_context": web_context or "(no web search results)",
                "chat_history": self.chat_history,
                "input": question,
            })
            return response.content
        except Exception as e:
            print(f"[LLM synthesis error: {e}]")
            return ("I ran into a problem generating an answer. "
                    "Please try rephrasing your question, or consult a doctor.")

    def _is_low_confidence(self, answer: str) -> bool:
        a = answer.lower()
        return any(p in a for p in LOW_CONFIDENCE_PHRASES)

    # ------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------
    def reset_history(self) -> None:
        self.chat_history = []

    def ask(self, question: str) -> str:
        """
        Main entry point. Pipeline:
          1. Check unblock commands FIRST (so 'unblock X' isn't read as 'block X')
          2. Check block commands
          3. Reject input that touches a blocked topic
          4. Topic gate: refuse non-medical questions BEFORE retrieval
          5. Fetch KB + Tavily contexts
          6. Synthesize a combined answer
          7. Filter the final answer against the blacklist
        """
        question = question.strip()
        if not question:
            return "(empty question)"

        # 1. Check UNBLOCK commands first.
        # Order matters: "unblock cancer" contains the substring "block cancer",
        # so without checking unblock first the block pattern wins.
        unblock_target = self._detect_unblock_command(question)
        if unblock_target:
            self.unblock_topic(unblock_target)
            reply = f"Okay, '{unblock_target}' is no longer blocked."
            self._record_turn(question, reply)
            return reply

        # 2. Check BLOCK commands
        block_target = self._detect_block_command(question)
        if block_target:
            self.block_topic(block_target)
            reply = f"Got it — I'll avoid talking about '{block_target}' from now on."
            self._record_turn(question, reply)
            return reply

        # 3. Reject the question if it touches a blocked topic
        hit = self._contains_blocked_topic(question)
        if hit:
            reply = (f"I've been asked not to discuss '{hit}'. "
                     "Please ask about something else, or unblock the topic first.")
            self._record_turn(question, reply)
            return reply

        # 4. Topic gate: refuse non-medical questions before retrieval
        if not self._is_medical_question(question):
            reply = NON_MEDICAL_REFUSAL
            self._record_turn(question, reply)
            return reply

        # 5. Fetch BOTH contexts (sequentially)
        kb_context, top_score = self._get_kb_context(question)
        web_context = self._get_web_context(question)

        # If neither source returned anything usable, bail early
        if not kb_context and not web_context:
            reply = ("I couldn't find information from either the knowledge base "
                     "or the web. Please consult a qualified doctor.")
            self._record_turn(question, reply)
            return reply

        # If the KB score is below the threshold, mark KB context as weak
        if top_score < RELEVANCE_THRESHOLD and kb_context:
            kb_context = (f"(Low-confidence match, score={top_score:.2f}.)\n\n"
                          + kb_context)

        # 6. Synthesize a combined answer
        answer = self._synthesize(question, kb_context, web_context)

        # 7. Filter the answer against the blacklist
        hit = self._contains_blocked_topic(answer)
        if hit:
            answer = (f"My answer touched on '{hit}', which is currently blocked. "
                      "Please rephrase your question or unblock the topic.")

        self._record_turn(question, answer)
        return answer

    def _record_turn(self, user_msg: str, bot_msg: str) -> None:
        self.chat_history.extend([
            HumanMessage(content=user_msg),
            AIMessage(content=bot_msg),
        ])

    # ------------------------------------------------------------
    # Interactive CLI
    # ------------------------------------------------------------
    def run_cli(self) -> None:
        print("\n" + "=" * 60)
        print("Medical Chatbot ready. Type 'exit' to quit.")
        print("Tips: 'don't talk about X' to block a topic,")
        print("      'unblock X' to allow it again,")
        print(f"      '{RESET_COMMAND}' to clear conversation history.")
        print("=" * 60 + "\n")

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBot: Take care! Please consult a doctor for medical advice.")
                break

            if not user_input:
                continue
            if user_input.lower() in EXIT_COMMANDS:
                print("Bot: Take care! Please consult a doctor for medical advice.")
                break
            if user_input.lower() == RESET_COMMAND:
                self.reset_history()
                print("Bot: Conversation history cleared.\n")
                continue

            answer = self.ask(user_input)
            print(f"\nBot: {answer}\n")


# ============================================================
# ENTRY POINT
# ============================================================
def main():
    load_dotenv()
    missing = [k for k in REQUIRED_ENV_KEYS if not os.getenv(k)]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            f"Please add them to your .env file."
        )
    print("API keys loaded successfully from .env")

    bot = ChatManager()
    bot.run_cli()


if __name__ == "__main__":
    main()
