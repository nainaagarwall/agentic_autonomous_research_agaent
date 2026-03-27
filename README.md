# 🤖 Autonomous Research Agent

> **Assignment 2 — LangChain Autonomous Research Agent**  
> Build an AI Agent that automatically researches a topic and generates a structured report.

---

## 📁 Project Structure

```
research_agent/
├── agent.py                  # Main agent — ReAct agent orchestration
├── report_formatter.py       # Converts report dict → polished Markdown
├── requirements.txt          # Python dependencies
├── .env.example              # API key template
├── README.md                 # This file
└── reports/
    ├── sample_output_1_ai_healthcare.md
    └── sample_output_2_quantum_computing.md
```

---

## 🧠 Architecture

```
User Input (Topic)
       │
       ▼
┌─────────────────────────────────────────────────┐
│              ResearchAgent (agent.py)            │
│                                                  │
│  ┌────────────────────────────────────────────┐ │
│  │         ReAct Agent (LangChain)            │ │
│  │  Thought → Action → Observation → Repeat   │ │
│  └────────────────────────────────────────────┘ │
│           │                    │                 │
│    ┌──────▼──────┐    ┌────────▼────────┐       │
│    │  WebSearch   │    │   Wikipedia     │       │
│    │ (DuckDuckGo) │    │  Knowledge Tool │       │
│    └─────────────┘    └─────────────────┘       │
│                                                  │
│  ┌────────────────────────────────────────────┐ │
│  │     Report Generator (LLM Synthesis)       │ │
│  │  Raw research → Structured JSON report     │ │
│  └────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────┐
│         ReportFormatter (report_formatter.py)    │
│         JSON → Formatted Markdown Report         │
└─────────────────────────────────────────────────┘
       │
       ▼
  reports/<topic>.md
```

---

## ⚙️ Setup

### 1. Clone & Install

```bash
git clone https://github.com/your-username/autonomous-research-agent
cd research_agent
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Edit .env and add your API key(s)
```

```env
ANTHROPIC_API_KEY=your_anthropic_api_key_here   # for Anthropic (default)
OPENAI_API_KEY=your_openai_api_key_here         # for OpenAI (optional)
```

> **No additional API keys needed!**  
> DuckDuckGo Search and Wikipedia are free with no keys required.

---

## 🚀 Usage

### Basic Usage (Anthropic, default)

```bash
python agent.py "Impact of AI in Healthcare"
```

### With OpenAI

```bash
python agent.py "Quantum Computing Future" --provider openai
```

### Custom Output Path

```bash
python agent.py "Climate Change Solutions" --output reports/climate_report.md
```

### Programmatic Usage

```python
from agent import ResearchAgent

agent = ResearchAgent(provider="anthropic")          # or "openai"
report_path = agent.generate_report_file(
    topic="Impact of AI in Healthcare",
    output_path="reports/ai_healthcare.md"
)
```

---

## 🛠 Tools Used

| Tool | Purpose | API Key Required |
|------|---------|-----------------|
| **DuckDuckGo Search** | Real-time web search for current news, stats, expert opinions | ❌ Free |
| **Wikipedia** | Background knowledge, history, definitions, established facts | ❌ Free |

---

## 📊 Output Format

Every generated report includes:

| Section | Description |
|---------|-------------|
| **Cover Page** | Title, date, tools used, agent type |
| **Table of Contents** | Linked navigation |
| **Introduction** | 4-paragraph overview, relevance, scope |
| **Key Findings** | 5 findings with titles and detailed content |
| **Challenges** | 4 challenges with explanations |
| **Future Scope** | 4 future directions |
| **Conclusion** | 3-4 paragraph synthesis |
| **References** | 7 cited sources |

---

## 📋 Requirements

```
langchain>=0.2.0
langchain-community>=0.2.0
langchain-anthropic>=0.1.15
langchain-openai>=0.1.0
anthropic>=0.25.0
openai>=1.30.0
duckduckgo-search>=6.1.0
wikipedia>=1.4.0
python-dotenv>=1.0.0
```

---

## 📂 Sample Outputs

Two complete sample reports are included in `/reports/`:

1. **`sample_output_1_ai_healthcare.md`** — *Impact of AI in Healthcare*
2. **`sample_output_2_quantum_computing.md`** — *Quantum Computing: Current State and Future Prospects*

---

## 🔍 How the ReAct Agent Works

The agent uses the **ReAct (Reasoning + Acting)** pattern:

```
Thought:  "I need background on AI in healthcare first"
Action:   Wikipedia
Input:    "Artificial intelligence healthcare"
Observe:  [Wikipedia article content]

Thought:  "Now I need recent statistics and news"
Action:   WebSearch
Input:    "AI healthcare market size 2024"
Observe:  [Search results]

Thought:  "I need info on specific applications"
Action:   WebSearch
Input:    "AI medical imaging diagnosis accuracy 2024"
Observe:  [Search results]

... (repeats 4-6 more times for full coverage)

Thought:  "I have enough to compile a comprehensive report"
Final Answer: [RESEARCH COMPLETE]
```

After the agent gathers raw research, a second LLM call synthesizes all observations into the structured JSON report, which is then formatted into the final Markdown document.

---

## 📄 License

MIT License — free to use, modify, and distribute.
