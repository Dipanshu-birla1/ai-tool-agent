# AI Tool Agent

A minimal tool-calling AI agent built with OpenAI Chat Completions and Streamlit for Codomax Generative AI Internship Module 05 (AI Agents, Tools & Automation).

## Agent Loop

The agent processes each user request through a multi-step loop (up to 4 iterations by default):

```
Understand Task -> Decide Action -> Use Tool -> Process Result -> Respond
```

If the model requests one or more tools, each tool is executed locally, its output is appended to the conversation context, and the loop continues until the model produces a final response or reaches the step limit.

## Available Tools

- `calculate(expression)`: Safely evaluates arithmetic expressions using Python's `ast` module.
- `wiki_summary(topic)`: Fetches a short topic summary from the Wikipedia REST API.
- `format_json_note(title, bullets)`: Formats a title and bullet points into a structured JSON note.

## Setup

Clone the repository and open it in VS Code:

```bash
git clone git@github.com:Dipanshu-birla1/ai-tool-agent.git
cd ai-tool-agent
code .
```

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root with your OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## Run

Start the Streamlit application:

```bash
streamlit run app.py
```
