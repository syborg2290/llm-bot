import re
import time
import json
import streamlit as st
from langchain_core.documents import Document
from typing import Dict, Any
from datetime import datetime
from functions.chat_with_vectordb import create_deepseek_chain
from functions.vector_db import get_retriever, process_pdf_and_create_vector_db

# Feedback storage setup
FEEDBACK_FILE = "feedback_log.json"
try:
    with open(FEEDBACK_FILE, "r") as f:
        feedback_data = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    feedback_data = {"entries": [], "corrections": {}}


def save_feedback():
    """Save feedback with custom JSON encoder"""

    class FeedbackEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, Document):
                return serialize_document(obj)
            return super().default(obj)

    try:
        with open(FEEDBACK_FILE, "w") as f:
            json.dump(feedback_data, f, indent=2, cls=FeedbackEncoder)
    except Exception as e:
        st.error(f"Failed to save feedback: {str(e)}")


def stream_response(
    response: str,
    container: st.delta_generator.DeltaGenerator,
    typing_speed: float = 0.04,
) -> None:
    """Simulates natural typing with feedback-aware formatting"""
    try:
        words = re.split(r"(\s+|\n)", response)
        words = [w for w in words if w]

        full_response = ""
        for i, word in enumerate(words):
            full_response = "".join(words[: i + 1])
            cursor = "▌" if i % 3 == 0 else ""

            # Highlight confidence-based sections
            if "CONFIDENCE:" in full_response:
                container.markdown(
                    f"<span style='color: #f59e0b'>{full_response}{cursor}</span>",
                    unsafe_allow_html=True,
                )
            else:
                container.markdown(f"{full_response}{cursor}", unsafe_allow_html=True)

            time.sleep(min(calculate_typing_delay(word, typing_speed), 0.15))

        container.markdown(full_response, unsafe_allow_html=True)
    except Exception as e:
        container.error(f"Error streaming response: {str(e)}")


def calculate_typing_delay(word: str, base_speed: float) -> float:
    """Calculate dynamic typing delay based on word characteristics."""
    delay = base_speed
    if len(word) > 15:  # Long words
        delay *= 1.5
    if re.search(r"[.!?]$", word):  # Sentence endings
        delay *= 2
    if re.search(r"\n", word):  # New paragraphs
        delay *= 1.2
    return min(delay, 0.15)  # Prevent excessive delays


def serialize_document(doc: Any) -> Dict:
    """Safe serialization for LangChain documents"""
    if hasattr(doc, "page_content") and hasattr(doc, "metadata"):
        return {"page_content": doc.page_content, "metadata": dict(doc.metadata)}
    return str(doc)


def collect_feedback(message_id: str, feedback_type: str, correction: str = ""):
    """Store user feedback with document serialization"""
    entry = {
        "timestamp": datetime.now().isoformat(),
        "message_id": message_id,
        "type": feedback_type,
        "correction": correction,
        "context": [
            {
                "role": msg["role"],
                "content": msg["content"],
                # Serialize documents in sources
                "sources": [serialize_document(d) for d in msg.get("sources", [])],
            }
            for msg in st.session_state.messages
        ],
    }

    feedback_data["entries"].append(entry)

    if feedback_type == "correction" and correction:
        feedback_data["corrections"][message_id] = correction
        update_knowledge_base(correction)

    save_feedback()


def update_knowledge_base(correction: str):
    """Improve the vector DB with validated corrections"""
    try:
        # Create temporary correction document
        temp_path = "corrections.md"
        with open(temp_path, "w") as f:
            f.write(correction)

        # Process and merge with existing knowledge
        process_pdf_and_create_vector_db(
            temp_path,
            chunk_size=500,
            chunk_overlap=100,
            progress_callback=lambda x: st.spinner(
                f"Updating knowledge base ({int(x*100)}%)..."
            ),
        )
        st.toast("Knowledge base updated with new information!", icon="✅")
    except Exception as e:
        st.error(f"Failed to update knowledge base: {str(e)}")


def process_user_query(prompt: str) -> Dict[str, Any]:
    """Enhanced QA processing with feedback integration"""
    try:
        with st.spinner("🔍 Analyzing query..."):
            retriever = get_retriever()
            qa_chain = create_deepseek_chain(retriever)

            # Check for existing corrections
            similar_corrections = [
                c
                for _, c in feedback_data["corrections"].items()
                if c.lower() in prompt.lower()
            ]

            result = qa_chain.invoke(
                {"query": prompt, "known_corrections": "\n".join(similar_corrections)}
            )

            return {
                "id": f"msg_{datetime.now().timestamp()}",
                "content": result.get("result"),
                "sources": result.get("source_documents", []),
                "confidence": result.get("confidence", 0.7),
            }
    except Exception as e:
        st.error(f"Error processing query: {str(e)}")
        return {"error": str(e)}


def render_feedback_ui(message_id: str):
    """Interactive feedback components"""
    col1, col2, col3 = st.columns([1, 1, 3])
    customer_reaction = "positive"
    with col1:
        if st.button("👍", key=f"{message_id}_good"):
            customer_reaction = "positive"
            st.toast("Thanks for your feedback!", icon="😊")
    with col2:
        if st.button("👎", key=f"{message_id}_bad"):
            customer_reaction = "negative"
    with col3:
        if st.checkbox("Show sources", key=f"{message_id}_sources"):
            st.json(st.session_state.current_sources)

    collect_feedback(message_id, customer_reaction)

    if customer_reaction == "negative":
        correction = st.text_input(
            "What should we improve?", key=f"{message_id}_correction"
        )
        if correction:
            collect_feedback(message_id, "correction", correction)


def chat_interface() -> None:
    """Main chat interface with feedback integration"""
    st.title("🤖 Webmotech Assistant v2.1")

    # Session initialization
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "🌟 Welcome! I'm constantly learning - please rate my answers!",
            }
        ]

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "id" in msg:
                render_feedback_ui(msg["id"])

    # Handle input
    if prompt := st.chat_input("How can I help you today?"):
        # Store user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Process query
        with st.chat_message("assistant"):
            response_container = st.empty()
            result = process_user_query(prompt)

            if "error" not in result:
                # Stream response
                response_content = (
                    f"CONFIDENCE: {result['confidence']:.0%}\n{result['content']}"
                )
                stream_response(response_content, response_container)

                # Store with metadata
                msg_entry = {
                    "role": "assistant",
                    "content": response_content,
                    "id": result["id"],
                    "sources": result["sources"],
                }
                st.session_state.messages.append(msg_entry)
                st.session_state.current_sources = result["sources"]

                # Immediate feedback UI
                render_feedback_ui(result["id"])


if __name__ == "__main__":
    chat_interface()
