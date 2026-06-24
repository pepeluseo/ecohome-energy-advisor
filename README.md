# EcoHome Energy Advisor

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-Agentic%20AI-green)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-purple)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange)
![SQLite](https://img.shields.io/badge/SQLite-Local%20Database-lightgrey)
![Status](https://img.shields.io/badge/Status-Completed-success)

## EcoHome Energy Advisor

**EcoHome Energy Advisor** is an AI-powered smart-home energy optimization agent that helps users reduce electricity costs and improve solar self-consumption. The project combines database queries, dynamic mock weather and electricity pricing tools, retrieval-augmented generation (RAG), and LLM-based evaluation to provide practical energy recommendations.

The agent is designed to answer real-world smart-home questions such as:

- When should I charge my electric vehicle?
- When should I run appliances to reduce costs?
- How can I maximize solar power usage?
- How much could I save by shifting energy usage away from peak hours?
- When should I charge or discharge a home battery?

---

## Project Highlights

- **Agentic AI Workflow** using LangGraph `StateGraph`.
- **Dynamic Weather Forecast Tool** generating hourly temperature, condition, humidity, wind speed, and solar irradiance values.
- **Dynamic Electricity Pricing Tool** generating time-of-use hourly rates.
- **SQLite Energy Database** for historical consumption and solar generation data.
- **RAG Pipeline** using ChromaDB and OpenAI embeddings through the Vocareum-compatible endpoint.
- **Energy Savings Calculator** for estimating kWh, cost, percentage, and annual savings.
- **LLM-as-a-Judge Evaluation** for semantic response quality and tool usage assessment.
- **Structured JSON Outputs** with test results and evaluation reports.

---

## Screenshots

The following screenshots demonstrate key project outputs.

### Vector Search Test

This screenshot shows the RAG vector search test over the energy-saving knowledge base.

![Testing Vector Search](screenshots/Testing_Vector_Search.png)

### Energy Tips Search Tool

This screenshot shows the `search_energy_tips` tool returning relevant energy-saving recommendations.

![Testing search_energy_tips Tool](screenshots/Testing_search_energy_tips_Tool.png)

### Evaluation Report

This screenshot shows the final evaluation report generated after running the 10 test scenarios.

![Evaluation Report](screenshots/Evaluation_report.png)

---

## Architecture

```text
User Question
     |
     v
EcoHome Energy Advisor Agent
     |
     +--> understand_request
     |       - Detects intent
     |       - Selects tools
     |
     +--> retrieve_data
     |       - Weather forecast
     |       - Electricity pricing
     |       - Energy usage data
     |       - Solar generation data
     |       - RAG energy tips
     |       - Savings calculation
     |
     +--> generate_recommendation
             - Builds structured answer
             - Explains data used
             - Provides time-window recommendations
             - Includes tool transparency
```

---

## Project Structure

```text
ecohome-energy-advisor/
├── agent.py
├── tools.py
├── requirements.txt
├── README.md
├── test_results.json
├── evaluation_report.json
├── 01_db_setup.ipynb
├── 02_rag_setup.ipynb
├── 03_run_and_evaluate.ipynb
├── models/
│   ├── __init__.py
│   └── energy.py
├── data/
│   ├── energy_data.db
│   ├── vectorstore/
│   └── documents/
│       ├── tip_device_best_practices.txt
│       └── tip_energy_savings.txt
└── screenshots/
    ├── Evaluation_report.png
    ├── Testing_search_energy_tips_Tool.png
    └── Testing_Vector_Search.png
```

---

## Main Components

| Component | Description |
|---|---|
| `agent.py` | Defines the EcoHome Energy Advisor workflow using LangGraph. |
| `tools.py` | Contains all tools used by the agent, including weather, pricing, database, RAG, and savings tools. |
| `models/energy.py` | Defines the database models and database manager. |
| `01_db_setup.ipynb` | Creates and populates the SQLite database. |
| `02_rag_setup.ipynb` | Builds the ChromaDB vector store from local energy-saving documents. |
| `03_run_and_evaluate.ipynb` | Runs the agent, evaluates outputs, and generates final JSON reports. |
| `test_results.json` | Stores structured outputs from the 10 test cases. |
| `evaluation_report.json` | Stores the final LLM-assisted evaluation report. |

---

## Agent Tools

The agent has access to seven tools:

| Tool | Purpose |
|---|---|
| `get_weather_forecast` | Generates dynamic mock weather and solar irradiance data. |
| `get_electricity_prices` | Generates dynamic time-of-use electricity prices. |
| `query_energy_usage` | Queries historical device-level consumption data from SQLite. |
| `query_solar_generation` | Queries historical solar generation data from SQLite. |
| `get_recent_energy_summary` | Summarizes recent energy usage and solar generation. |
| `search_energy_tips` | Retrieves relevant energy-saving tips using ChromaDB and embeddings. |
| `calculate_energy_savings` | Calculates potential kWh, cost, percentage, and annualized savings. |

---

## Example Questions

The EcoHome agent can respond to questions like:

```text
When should I charge my electric car tomorrow to minimize cost and maximize solar power?
```

```text
What temperature should I set my thermostat on Wednesday afternoon if electricity prices spike?
```

```text
Suggest three ways I can reduce energy use based on my usage history.
```

```text
How much can I save by running my dishwasher during off-peak hours?
```

```text
When should I charge and discharge my home battery to reduce electricity costs?
```

```text
Create a daily energy optimization plan for EV charging, HVAC, appliances, and solar usage.
```

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ecohome-energy-advisor.git
cd ecohome-energy-advisor
```

### 2. Create a virtual environment

#### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

#### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## API Key Configuration

This project uses the Vocareum-compatible OpenAI endpoint for embeddings and LLM evaluation.

Do **not** hardcode API keys in the repository.

Use runtime environment variables inside the notebooks:

```python
import os
from getpass import getpass

OPENAI_BASE_URL = "https://openai.vocareum.com/v1"

if not os.getenv("VOCAREUM_API_KEY"):
    os.environ["VOCAREUM_API_KEY"] = getpass("Paste your VOCAREUM_API_KEY: ")

os.environ["OPENAI_API_KEY"] = os.environ["VOCAREUM_API_KEY"]
```

Before pushing to GitHub, verify that no real key appears in the project files.

---

## How to Run

Run the notebooks in this order:

### 1. Database Setup

```text
01_db_setup.ipynb
```

This notebook creates the SQLite database and inserts sample energy usage and solar generation data.

### 2. RAG Setup

```text
02_rag_setup.ipynb
```

This notebook loads energy-saving documents, chunks them, creates embeddings, and persists the ChromaDB vector store.

### 3. Agent Run and Evaluation

```text
03_run_and_evaluate.ipynb
```

This notebook initializes the agent, runs example questions, executes 10 evaluation test cases, and generates final JSON outputs.

---

## Evaluation

The project includes an evaluation framework based on:

- 10 scenario-based test cases.
- LLM-as-a-Judge response evaluation.
- LLM-as-a-Judge tool usage evaluation.
- Final LLM-generated strengths, weaknesses, and recommendations.

The generated output files are:

```text
test_results.json
evaluation_report.json
```

---

## Security Checklist Before Publishing

Before pushing to GitHub:

- Ensure `.env` files are not committed.
- Ensure `.venv/` is not committed.
- Ensure no API key beginning with `voc-` exists in tracked files.
- Ensure notebooks do not expose secrets in outputs.
- Ensure screenshots do not show secrets.

Recommended `.gitignore`:

```gitignore
.env
*.env
.venv/
__pycache__/
.ipynb_checkpoints/
*.pyc
.DS_Store
.vscode/
```

PowerShell secret check:

```powershell
Select-String -Path .\* -Pattern "voc-" -Recurse
```

---

## Results Summary

The final version of the project demonstrates an end-to-end smart-home energy advisor capable of:

- Selecting relevant tools for each user question.
- Querying historical energy and solar data.
- Retrieving energy-saving tips through RAG.
- Generating actionable recommendations with cost and time-window guidance.
- Evaluating responses and tool usage with an LLM-based judge.

---

## Future Improvements

Potential future enhancements include:

- Integration with real weather APIs.
- Integration with real utility pricing APIs.
- Carbon intensity optimization.
- Personalized household appliance schedules.
- Dashboard visualization for usage, generation, and savings.
- More advanced forecasting and optimization algorithms.

---

## License

This project is for educational purposes.
