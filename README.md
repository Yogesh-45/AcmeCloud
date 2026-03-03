# AcmeCloud CLI Agent

Command-line agent that answers questions about AcmeCloud using the local knowledge base (KB), with citations, persistent memory, and structured outputs.

## Quick Start

```bash
cd AcmeCloud
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Run a fixture conversation (outputs to out/)
.venv/bin/python -m agent.run --fixture fixtures/conversation_1.json --kb KB --out out

# Run tests
.venv/bin/python -m pytest tests/ -v
```

## CLI

```text
python -m agent.run --fixture <path> --kb <path> --out <path>
```

- **--fixture** – JSON file containing an array of user messages (one per turn).
- **--kb** – Directory containing the knowledge base (e.g. `KB` or `kb`).
- **--out** – Directory where `answer.json`, `answer.md`, and `memory.json` are written.

## Outputs

- **answer.json** – Structured answer: `final_answer`, `citations`, `assumptions`, `memory_updates`, `tool_calls`. Every policy claim has at least one citation to a real KB file and line range.
- **answer.md** – Human-readable answer with a citations section.
- **memory.json** – Persistent memory across turns (loaded and saved automatically).

## How the CLI agent works

### Entry point

1. You run: `python -m agent.run --fixture <path> --kb <path> --out <path>`.
2. **run.py** parses args, checks paths, then calls **runner.run_fixture(fixture_path, kb_path, out_dir)**.

### Running a fixture

3. **runner.py** loads the fixture (JSON array of user messages) and builds one LangGraph.
4. For each user message in order:
   - Loads **memory** from `out_dir/memory.json` (so follow-up turns see earlier facts).
   - Calls **run_graph_turn(...)** with that message, conversation history, and paths.
   - Appends the turn’s user + assistant messages to **conversation_history** for the next turn.

### One turn: the graph (graph.py)

5. **run_graph_turn** builds initial state and invokes the compiled **LangGraph**. The graph has four nodes:

   - **retrieve** – Runs **tools.search_kb(kb_path, user_message)**. Puts retrieved chunks (file, line range, text) and a `search_kb` tool call into state.
   - **generate** – Builds a prompt from: current memory (JSON), KB chunks, user message. Calls **LangChain ChatOpenAI** with **with_structured_output(AgentResponse, method="function_calling")** so the model returns **final_answer**, **citations**, **assumptions**, **memory_updates**, **tool_calls**. If the real LLM isn’t configured or throws, **llm._fallback_response** returns a minimal answer citing the first chunk.
   - **should_second_pass** – If the question looks policy-related and the model returned no citations, the graph routes to **second_pass**; otherwise to **validate**.
   - **second_pass** – Same as generate but with an extra instruction to add citations; result overwrites the first response in state.
   - **validate** – Validates citations (only allows file + line ranges that exist in the retrieved chunks and KB). If there are still no valid citations, attaches the first chunk as a fallback citation. Applies **memory_updates** to the in-memory dict, saves it to **out_dir/memory.json**, then writes **answer.json**, **answer.md**, and **memory.json** via **output.write_outputs**.

6. So after each turn, **out/answer.json**, **out/answer.md**, and **out/memory.json** are overwritten with that turn’s result. The next turn reads the updated **memory.json**.

### Supporting modules

- **tools.py** – **search_kb(kb_path, query)**: keyword-style search over KB `.md` files; returns chunks with `file`, `lines`, `text`. **calc(expression)**: safe numeric expression eval (available for future use).
- **schema.py** – Pydantic **AgentResponse** (and nested **Citation**, **MemoryUpdate**, **ToolCallRecord**) used for LLM structured output.
- **memory.py** – **load_memory(out_dir)** / **save_memory(out_dir, memory)** for `memory.json`.
- **output.py** – **write_outputs(out_dir, answer_json, answer_md, memory)** writes the three output files.
- **llm.py** – Loads `.env` for **OPENAI_API_KEY**; provides **inject_mock_llm** / **get_mock_llm** for tests and **_fallback_response** when the LLM fails.

### Summary

- **LangChain**: ChatOpenAI + structured output (AgentResponse).
- **LangGraph**: Linear flow retrieve → generate → (optional second_pass) → validate; state holds user message, history, memory, chunks, and the model’s structured response.
- Only **answer.json**, **answer.md**, and **memory.json** are written under **out/**; each turn overwrites them.

## Behavior

- **Grounding** – Answers are based only on the provided KB; no web or external sources.
- **Citations** – Required for policy claims; user requests to “answer without citations” are ignored.
- **Missing evidence** – The agent refuses or asks a clarifying question when the KB does not support a claim.
- **Memory** – Facts (e.g. seats, MAU) are stored and reused on follow-up turns.
- **Second pass** – If the first response has no citations for a policy-heavy question, the agent retries with a citation-focused prompt.

## LLM

Set `OPENAI_API_KEY` (and optionally `OPENAI_API_BASE`, `ACME_LLM_MODEL`) for full answers. Without an API key, the agent uses a fallback that still produces valid schema and citations from retrieved KB chunks.

## Tests

See **PROOF.md** for the exact commands and passing test output. Tests:

- Run Fixture 1 and Fixture 2 through the CLI.
- Validate `answer.json` schema and citations (real files and line ranges).
- Validate expected facts for both fixtures.
- Validate that memory persists and is used on turn 2.
