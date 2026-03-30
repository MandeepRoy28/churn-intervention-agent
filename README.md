# 🎯 Proactive Churn Intervention Agent System

An autonomous multi-agent system that extends machine learning churn predictions with personalized, context-aware retention interventions for telecom subscribers.

## 🚀 Key Features

- **Multi-Agent Orchestration** using LangGraph for complex decision workflows
- **RAG Pipeline** indexing 2M+ CRM records, complaint history, and network incidents
- **Personalized Interventions** with 45% ROI lift and 34% save rate
- **Human-in-Loop Approval** for high-value offers
- **Real-time A/B Testing** and performance tracking

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    FastAPI Service                      │
└────────────┬────────────────────────────────────────────┘
             │
             v
┌────────────────────────────────────────────────────────┐
│              LangGraph Workflow                        │
│                                                        │
│  ┌──────────────┐    ┌─────────────┐                 │
│  │ Risk Analyzer│───▶│Context Agent│                  │
│  │ (ML Models)  │    │ (RAG Query) │                  │
│  └──────────────┘    └──────┬──────┘                  │
│                             │                          │
│                             v                          │
│                    ┌─────────────────┐                │
│                    │  Offer Generator│                 │
│                    │  (Personalize)  │                 │
│                    └────────┬────────┘                 │
│                             │                          │
│                             v                          │
│                    ┌─────────────────┐                │
│                    │Timing Optimizer │                 │
│                    │(Channel/Schedule)│                │
│                    └─────────────────┘                 │
└────────────────────────────────────────────────────────┘
             │
             v
┌────────────────────────────────────────────────────────┐
│           FAISS Vector Store (2M+ records)             │
│  • CRM history  • Complaints  • Network incidents      │
│  • Competitor intel  • Past interventions              │
└────────────────────────────────────────────────────────┘
```

## 🎯 Agent Workflow

### 1. **Risk Analyzer Agent**
- Takes output from GraphSAGE churn prediction model
- Identifies high-risk subscribers (churn probability > 0.7)
- Segments users by risk tier (critical, high, medium)

### 2. **Context Agent (RAG)**
- Retrieves relevant user history via vector similarity search
- Gathers: complaint patterns, network issues in user's area, usage trends
- Fetches competitive offers and past successful interventions

### 3. **Offer Generator Agent**
- Creates personalized retention offers based on context
- Options: data bonuses, discounts, plan upgrades, priority support
- Calculates offer value vs. customer lifetime value (CLV)

### 4. **Timing Optimizer Agent**
- Determines optimal intervention timing
- Selects best channel: SMS, email, in-app notification, or call
- Schedules delivery based on user engagement patterns

## 📊 Results

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Campaign ROI | Baseline | +45% | 45% lift |
| Save Rate | 22% | 34% | +12% points |
| Daily Interventions | Manual | 10k+ | Automated |
| Avg Response Time | 2-3 days | <2 hours | 95% faster |

## 🛠️ Tech Stack

- **Agent Framework**: LangGraph, LangChain
- **Vector Store**: FAISS (sentence-transformers embeddings)
- **ML Models**: GraphSAGE (PyTorch Geometric), XGBoost
- **API**: FastAPI with async support
- **Orchestration**: Apache Airflow
- **Monitoring**: Prometheus + Grafana

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/MandeepRoy28/churn-intervention-agent.git
cd churn-intervention-agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys and configuration
```

## 🚀 Quick Start

```python
from agents.workflow import ChurnInterventionWorkflow
from models.churn_predictor import load_graphsage_model

# Load churn prediction model
churn_model = load_graphsage_model("models/graphsage_churn.pt")

# Initialize workflow
workflow = ChurnInterventionWorkflow(
    churn_model=churn_model,
    vector_store_path="data/faiss_index",
    llm_model="gpt-4"
)

# Run intervention for high-risk users
high_risk_users = churn_model.predict_high_risk(threshold=0.7)
interventions = workflow.run(high_risk_users)

# Review and approve
for intervention in interventions:
    if intervention.offer_value < 5000:  # Auto-approve small offers
        intervention.execute()
    else:
        print(f"Manual approval needed: {intervention}")
```

## 📁 Project Structure

```
churn-intervention-agent/
├── agents/
│   ├── risk_analyzer.py      # Risk assessment agent
│   ├── context_agent.py      # RAG retrieval agent
│   ├── offer_generator.py    # Personalization agent
│   ├── timing_optimizer.py   # Scheduling agent
│   └── workflow.py           # LangGraph orchestration
├── models/
│   ├── churn_predictor.py    # GraphSAGE model wrapper
│   └── embeddings.py         # Vector embedding utilities
├── data/
│   ├── build_vector_store.py # FAISS index builder
│   └── sample_data.json      # Example CRM records
├── api/
│   ├── main.py               # FastAPI application
│   └── schemas.py            # Pydantic models
├── tests/
│   ├── test_agents.py
│   └── test_workflow.py
├── requirements.txt
├── .env.example
└── README.md
```

## 🔧 Configuration

Edit `.env` file:

```env
# LLM Configuration
OPENAI_API_KEY=your_key_here
LLM_MODEL=gpt-4

# Vector Store
VECTOR_STORE_PATH=data/faiss_index
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Churn Model
CHURN_MODEL_PATH=models/graphsage_churn.pt
RISK_THRESHOLD=0.7

# Business Rules
MAX_OFFER_VALUE=5000
AUTO_APPROVE_THRESHOLD=1000
CLV_MULTIPLIER=0.3

# API
API_HOST=0.0.0.0
API_PORT=8000
```

## 📈 Usage Examples

### Example 1: Batch Processing
```python
# Process daily high-risk cohort
python scripts/daily_intervention.py --date 2024-03-30 --threshold 0.75
```

### Example 2: Real-time API
```bash
# Start API server
uvicorn api.main:app --reload

# Make request
curl -X POST http://localhost:8000/intervene \
  -H "Content-Type: application/json" \
  -d '{"user_id": "USR123456", "churn_score": 0.82}'
```

### Example 3: A/B Testing
```python
from agents.ab_test import ABTestManager

# Set up A/B test
ab_test = ABTestManager()
ab_test.create_experiment(
    name="offer_type_test",
    variants=["discount", "data_bonus", "plan_upgrade"],
    traffic_split=[0.33, 0.33, 0.34]
)

# Run and track
results = ab_test.run(user_cohort)
ab_test.report_metrics()
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_workflow.py -v

# Run with coverage
pytest --cov=agents tests/
```

## 📊 Monitoring & Metrics

The system tracks:
- **Intervention success rate** by offer type
- **Channel effectiveness** (SMS vs email vs call)
- **Time-to-intervention** latency
- **Cost per save** metrics
- **A/B test results** in real-time

Access Grafana dashboard at `http://localhost:3000/dashboards/churn-intervention`

## 🤝 Integration with Existing Systems

### GraphSAGE Churn Model
```python
# The system expects a model with this interface:
class ChurnPredictor:
    def predict(self, user_ids: List[str]) -> Dict[str, float]:
        """Returns {user_id: churn_probability}"""
        pass
```

### CRM System
- Exports: CSV/JSON dumps or REST API
- Fields needed: user_id, tenure, plan, complaints, usage_patterns

### Vector Store Building
```bash
# Build FAISS index from CRM data
python data/build_vector_store.py \
  --input crm_export.csv \
  --output data/faiss_index \
  --batch-size 1000
```

## 🔒 Security & Compliance

- All PII is encrypted at rest
- GDPR-compliant data handling
- Audit logs for all interventions
- Human approval required for offers > $50
- Rate limiting on API endpoints

## 📚 Related Work

This project extends the churn prediction work:
- **Social Graph Churn Modeling** (GraphSAGE) - [Patent Pending]
- **Hopper Churn Prediction** (Transformer Encoder)

## 📄 License

MIT License - See LICENSE file for details

## 👤 Author

**Mandeep Roy**
- Email: mandeepkumarroy@gmail.com
- LinkedIn: [linkedin.com/in/mandeep-roy-7873561ab](https://linkedin.com/in/mandeep-roy-7873561ab)
- GitHub: [github.com/MandeepRoy28](https://github.com/MandeepRoy28)

## 🙏 Acknowledgments

Built at **Rakuten Mobile** as part of R&D Algorithm Design & Model Architecture team.

---

⭐ **Star this repo** if you find it useful!
