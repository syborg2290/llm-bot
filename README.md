# AI Business Assistant 🤖

![AI Assistant Architecture](https://via.placeholder.com/800x400.png?text=Multi-Agent+System+Architecture)

A sophisticated multi-agent system powered by CrewAI that combines document analysis, project management, and customer relationship capabilities through an intuitive Streamlit interface.

## Key Features ✨

- **Multi-Agent Collaboration**
  - 🤖 Company Information Agent - Document-based Q&A
  - 🛠 Project Inquiry Agent - Requirements Gathering
  - 📧 Lead Management Agent - Email Handling
  - 👋 Greeting Agent - Conversational Interface

- **Advanced Capabilities**
  - RAG (Retrieval-Augmented Generation) with ChromaDB
  - Real-time response streaming
  - Context-aware conversation handling
  - Email validation & SMTP integration
  - Dynamic agent routing using LLM

## Tech Stack 🛠️

- **Core AI**
  - CrewAI (Multi-Agent Framework)
  - Ollama (Local LLM - DeepSeek-R1)
  - LangChain (Tool Integration)

- **Infrastructure**
  - ChromaDB (Vector Storage)
  - Streamlit (Web Interface)
  - SMTP (Email Handling)

## Getting Started 🚀

### Prerequisites

- Python 3.10+
- Ollama (Local LLM Server)
- SMTP Credentials (Optional)

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/ai-business-assistant.git
cd ai-business-assistant

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Set up Ollama
ollama pull deepseek-ai/deepseek-r1:1.5b-chat
ollama pull mxbai-embed-large

# Save installed dependencies
pip freeze > requirements.txt
```

## License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for more details.

## Contact
For questions or support, reach out via [email@example.com](mailto:email@example.com).

