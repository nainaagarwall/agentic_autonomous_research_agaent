"""
Autonomous Research Agent using LangChain
Supports: Web Search (DuckDuckGo) + Wikipedia Knowledge Tool
"""

import os
import re
from datetime import datetime
from typing import Optional

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

from report_formatter import ReportFormatter


# ─── Tool Definitions ────────────────────────────────────────────────────────

def get_tools():
    """Initialize and return the two required tools."""

    # Tool 1: Web Search (DuckDuckGo — no API key needed)
    search = DuckDuckGoSearchRun()
    web_search_tool = Tool(
        name="WebSearch",
        func=search.run,
        description=(
            "Search the web for recent and relevant information on a topic. "
            "Use this to find current news, statistics, research papers, and expert opinions. "
            "Input should be a concise search query string."
        ),
    )

    # Tool 2: Wikipedia Knowledge Tool
    wikipedia = WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=4000)
    wiki_tool = Tool(
        name="Wikipedia",
        func=wikipedia.run,
        description=(
            "Look up detailed background knowledge, definitions, history, and factual information "
            "from Wikipedia. Use this for foundational understanding of concepts, key terms, "
            "historical context, and established facts. Input should be a topic or concept name."
        ),
    )

    return [web_search_tool, wiki_tool]


# ─── LLM Initialization ──────────────────────────────────────────────────────

def get_llm(provider: str = "anthropic", model: Optional[str] = None):
    """Return an LLM instance based on provider choice."""
    if provider.lower() == "openai":
        model = model or "gpt-4o"
        return ChatOpenAI(
            model=model,
            temperature=0.3,
            streaming=True,
            callbacks=[StreamingStdOutCallbackHandler()],
        )
    else:  # default: anthropic
        model = model or "claude-opus-4-5"
        return ChatAnthropic(
            model=model,
            temperature=0.3,
            max_tokens=8192,
        )


# ─── ReAct Prompt ────────────────────────────────────────────────────────────

REACT_PROMPT = PromptTemplate.from_template("""
You are an expert research analyst. Your task is to thoroughly research a topic and gather
comprehensive information to produce a detailed, structured academic report.

You have access to the following tools:
{tools}

Use the following format strictly:

Question: the input question you must answer
Thought: think about what information you need and which tool to use
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now have enough information to compile a comprehensive report
Final Answer: [RESEARCH COMPLETE - See structured report below]

---

RESEARCH GUIDELINES:
1. Start with Wikipedia to build foundational knowledge
2. Use WebSearch for recent developments, statistics, and expert opinions
3. Search at least 4-6 times using different queries to cover all report sections
4. Gather info for: Introduction, Key Findings (3-5), Challenges (3-4), Future Scope (3-4)
5. Note specific statistics, expert names, dates, and citations when found

Topic to research: {input}

{agent_scratchpad}
""")


# ─── Research Agent ───────────────────────────────────────────────────────────

class ResearchAgent:
    def __init__(self, provider: str = "anthropic", model: Optional[str] = None):
        self.llm = get_llm(provider, model)
        self.tools = get_tools()
        self.agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=REACT_PROMPT,
        )
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=True,
            max_iterations=12,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
        )
        self.formatter = ReportFormatter()

    def research(self, topic: str) -> dict:
        """Run the research agent on a topic and return structured data."""
        print(f"\n{'='*60}")
        print(f"  AUTONOMOUS RESEARCH AGENT")
        print(f"  Topic: {topic}")
        print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}\n")

        result = self.executor.invoke({"input": topic})

        # Compile gathered facts from intermediate steps
        raw_research = self._extract_research(result)

        # Generate the structured report via LLM
        report_data = self._generate_report(topic, raw_research)

        return report_data

    def _extract_research(self, agent_result: dict) -> str:
        """Combine all observations from agent steps into a research corpus."""
        steps = agent_result.get("intermediate_steps", [])
        corpus = []
        for action, observation in steps:
            corpus.append(f"[Tool: {action.tool}]\nQuery: {action.tool_input}\nResult:\n{observation}\n")
        return "\n---\n".join(corpus)

    def _generate_report(self, topic: str, raw_research: str) -> dict:
        """Use LLM to turn raw research into a structured report dict."""
        prompt = f"""
You are a senior research analyst. Based on the research data below, write a comprehensive,
well-structured report on: "{topic}"

RESEARCH DATA:
{raw_research}

Produce ONLY valid JSON (no markdown fences) with exactly this structure:
{{
  "topic": "<topic title>",
  "date": "<today's date>",
  "introduction": "<3-4 paragraph introduction covering overview, relevance, and scope>",
  "key_findings": [
    {{"title": "<Finding 1 Title>", "content": "<2-3 paragraphs with details and statistics>"}},
    {{"title": "<Finding 2 Title>", "content": "<2-3 paragraphs>"}},
    {{"title": "<Finding 3 Title>", "content": "<2-3 paragraphs>"}},
    {{"title": "<Finding 4 Title>", "content": "<2-3 paragraphs>"}},
    {{"title": "<Finding 5 Title>", "content": "<2-3 paragraphs>"}}
  ],
  "challenges": [
    {{"title": "<Challenge 1>", "content": "<detailed explanation>"}},
    {{"title": "<Challenge 2>", "content": "<detailed explanation>"}},
    {{"title": "<Challenge 3>", "content": "<detailed explanation>"}},
    {{"title": "<Challenge 4>", "content": "<detailed explanation>"}}
  ],
  "future_scope": [
    {{"title": "<Future Area 1>", "content": "<detailed explanation>"}},
    {{"title": "<Future Area 2>", "content": "<detailed explanation>"}},
    {{"title": "<Future Area 3>", "content": "<detailed explanation>"}},
    {{"title": "<Future Area 4>", "content": "<detailed explanation>"}}
  ],
  "conclusion": "<3-4 paragraph conclusion summarizing insights, implications, and outlook>",
  "references": ["<source 1>", "<source 2>", "<source 3>", "<source 4>", "<source 5>"]
}}
"""
        import json
        response = self.llm.invoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)

        # Strip any accidental markdown fences
        content = re.sub(r"```json|```", "", content).strip()

        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            # Fallback: extract JSON block
            match = re.search(r"\{.*\}", content, re.DOTALL)
            data = json.loads(match.group()) if match else {"topic": topic, "error": "Parsing failed"}

        data["date"] = datetime.now().strftime("%B %d, %Y")
        return data

    def generate_report_file(self, topic: str, output_path: Optional[str] = None) -> str:
        """Full pipeline: research → report dict → formatted PDF/markdown."""
        report_data = self.research(topic)
        if output_path is None:
            safe = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")
            output_path = f"reports/{safe}_report.md"

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.formatter.to_markdown(report_data, output_path)
        print(f"\n✅ Report saved to: {output_path}")
        return output_path


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Autonomous Research Agent")
    parser.add_argument("topic", type=str, help='Research topic (e.g., "Impact of AI in Healthcare")')
    parser.add_argument("--provider", default="anthropic", choices=["anthropic", "openai"])
    parser.add_argument("--model", default=None, help="Specific model name (optional)")
    parser.add_argument("--output", default=None, help="Output file path (optional)")
    args = parser.parse_args()

    agent = ResearchAgent(provider=args.provider, model=args.model)
    agent.generate_report_file(args.topic, args.output)
