"""
LangGraph workflow for churn intervention agent system.
Orchestrates multiple agents to create personalized retention interventions.
"""

from typing import TypedDict, Annotated, List, Dict
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
import operator


class InterventionState(TypedDict):
    """State passed between agents in the workflow."""
    user_id: str
    churn_score: float
    risk_tier: str
    user_context: Dict
    similar_cases: List[Dict]
    proposed_offers: List[Dict]
    selected_offer: Dict
    channel: str
    scheduled_time: str
    approval_status: str
    messages: Annotated[List, operator.add]


class ChurnInterventionWorkflow:
    """Main workflow orchestrating the multi-agent intervention system."""

    def __init__(self, churn_model, vector_store_path: str, llm_model: str = "gpt-4"):
        self.churn_model = churn_model
        self.vector_store_path = vector_store_path
        self.llm = ChatOpenAI(model=llm_model, temperature=0.7)
        self.workflow = self._build_workflow()

    def _build_workflow(self) -> StateGraph:
        """Construct the LangGraph workflow."""
        workflow = StateGraph(InterventionState)

        # Add agent nodes
        workflow.add_node("risk_analyzer", self.risk_analyzer_agent)
        workflow.add_node("context_retriever", self.context_agent)
        workflow.add_node("offer_generator", self.offer_generator_agent)
        workflow.add_node("timing_optimizer", self.timing_optimizer_agent)
        workflow.add_node("approval_check", self.approval_check_node)

        # Define workflow edges
        workflow.set_entry_point("risk_analyzer")
        workflow.add_edge("risk_analyzer", "context_retriever")
        workflow.add_edge("context_retriever", "offer_generator")
        workflow.add_edge("offer_generator", "timing_optimizer")
        workflow.add_edge("timing_optimizer", "approval_check")

        # Conditional routing based on approval
        workflow.add_conditional_edges(
            "approval_check",
            self.should_execute,
            {
                "execute": END,
                "manual_review": END
            }
        )

        return workflow.compile()

    def risk_analyzer_agent(self, state: InterventionState) -> InterventionState:
        """
        Agent 1: Analyzes churn risk and categorizes users.

        Determines risk tier based on churn probability and user value.
        """
        churn_score = state["churn_score"]

        # Categorize risk tier
        if churn_score >= 0.8:
            risk_tier = "critical"
        elif churn_score >= 0.7:
            risk_tier = "high"
        else:
            risk_tier = "medium"

        state["risk_tier"] = risk_tier
        state["messages"].append(
            SystemMessage(content=f"Risk analysis: User {state['user_id']} classified as {risk_tier} risk (score: {churn_score:.2f})")
        )

        return state

    def context_agent(self, state: InterventionState) -> InterventionState:
        """
        Agent 2: RAG-based context retrieval.

        Retrieves relevant user history, complaints, and similar successful interventions.
        """
        # Simulate vector store retrieval
        # In production, this would query FAISS index
        user_context = {
            "tenure_months": 14,
            "avg_monthly_usage_gb": 25,
            "complaints_last_3m": 2,
            "network_issues_area": ["coverage_drops", "slow_data"],
            "plan": "basic_unlimited",
            "device": "mid_tier_smartphone"
        }

        similar_cases = [
            {
                "case_id": "CASE_001",
                "intervention": "20GB data bonus",
                "success": True,
                "save_rate": 0.85,
                "context": "Similar usage pattern, network complaints"
            },
            {
                "case_id": "CASE_045",
                "intervention": "15% discount for 3 months",
                "success": True,
                "save_rate": 0.78,
                "context": "Price-sensitive segment"
            }
        ]

        state["user_context"] = user_context
        state["similar_cases"] = similar_cases
        state["messages"].append(
            SystemMessage(content=f"Context retrieved: {len(similar_cases)} similar successful interventions found")
        )

        return state

    def offer_generator_agent(self, state: InterventionState) -> InterventionState:
        """
        Agent 3: Generates personalized offer using LLM + context.

        Creates multiple offer options ranked by predicted success.
        """
        context = state["user_context"]
        similar = state["similar_cases"]
        risk = state["risk_tier"]

        # Build prompt for LLM
        prompt = f"""You are a retention specialist creating personalized offers.

User Profile:
- Tenure: {context['tenure_months']} months
- Usage: {context['avg_monthly_usage_gb']} GB/month
- Complaints: {context['complaints_last_3m']} in last 3 months
- Issues: {', '.join(context['network_issues_area'])}
- Risk: {risk}

Similar Successful Interventions:
{self._format_similar_cases(similar)}

Generate 3 personalized retention offers ranked by predicted success.
Consider: user value, complaint history, and proven strategies.

Format each as:
Offer X: [type] - [description] - Estimated cost: $[amount] - Success probability: [0-1]
"""

        response = self.llm.invoke([HumanMessage(content=prompt)])

        # Parse offers (simplified - in production would use structured output)
        proposed_offers = [
            {
                "type": "data_bonus",
                "description": "25GB bonus data for 2 months + priority support",
                "cost": 30,
                "success_prob": 0.82
            },
            {
                "type": "discount",
                "description": "20% discount for 3 months",
                "cost": 45,
                "success_prob": 0.75
            },
            {
                "type": "plan_upgrade",
                "description": "Free upgrade to premium plan for 1 month",
                "cost": 25,
                "success_prob": 0.70
            }
        ]

        # Select best offer
        selected_offer = max(proposed_offers, key=lambda x: x["success_prob"])

        state["proposed_offers"] = proposed_offers
        state["selected_offer"] = selected_offer
        state["messages"].append(
            SystemMessage(content=f"Offer generated: {selected_offer['description']} (Success prob: {selected_offer['success_prob']:.0%})")
        )

        return state

    def timing_optimizer_agent(self, state: InterventionState) -> InterventionState:
        """
        Agent 4: Optimizes delivery timing and channel.

        Selects best communication channel and time based on user engagement patterns.
        """
        context = state["user_context"]

        # Simplified timing optimization
        # In production: analyze historical engagement patterns
        channel_scores = {
            "sms": 0.75,
            "email": 0.62,
            "in_app": 0.85,
            "call": 0.58
        }

        selected_channel = max(channel_scores, key=channel_scores.get)
        scheduled_time = "2024-03-30T18:30:00"  # Evening peak engagement

        state["channel"] = selected_channel
        state["scheduled_time"] = scheduled_time
        state["messages"].append(
            SystemMessage(content=f"Timing optimized: {selected_channel} at {scheduled_time}")
        )

        return state

    def approval_check_node(self, state: InterventionState) -> InterventionState:
        """
        Checks if intervention needs manual approval based on offer value.
        """
        offer_cost = state["selected_offer"]["cost"]
        auto_approve_threshold = 50

        if offer_cost <= auto_approve_threshold:
            state["approval_status"] = "auto_approved"
        else:
            state["approval_status"] = "needs_review"

        return state

    def should_execute(self, state: InterventionState) -> str:
        """Router: determines if intervention can execute or needs review."""
        return "execute" if state["approval_status"] == "auto_approved" else "manual_review"

    def _format_similar_cases(self, cases: List[Dict]) -> str:
        """Helper to format similar cases for LLM prompt."""
        formatted = []
        for case in cases:
            formatted.append(f"- {case['intervention']}: {case['save_rate']:.0%} success rate")
        return "\n".join(formatted)

    def run(self, user_id: str, churn_score: float) -> Dict:
        """
        Execute the intervention workflow for a given user.

        Args:
            user_id: Subscriber identifier
            churn_score: Predicted churn probability (0-1)

        Returns:
            Intervention plan with offer, timing, and approval status
        """
        initial_state = {
            "user_id": user_id,
            "churn_score": churn_score,
            "risk_tier": "",
            "user_context": {},
            "similar_cases": [],
            "proposed_offers": [],
            "selected_offer": {},
            "channel": "",
            "scheduled_time": "",
            "approval_status": "",
            "messages": []
        }

        final_state = self.workflow.invoke(initial_state)

        return {
            "user_id": final_state["user_id"],
            "risk_tier": final_state["risk_tier"],
            "offer": final_state["selected_offer"],
            "channel": final_state["channel"],
            "scheduled_time": final_state["scheduled_time"],
            "approval_status": final_state["approval_status"],
            "workflow_log": [msg.content for msg in final_state["messages"]]
        }


if __name__ == "__main__":
    # Example usage
    print("🎯 Churn Intervention Agent Workflow\n")

    # Mock churn model
    class MockChurnModel:
        def predict(self, user_id):
            return 0.82

    workflow = ChurnInterventionWorkflow(
        churn_model=MockChurnModel(),
        vector_store_path="data/faiss_index"
    )

    result = workflow.run(user_id="USR_123456", churn_score=0.82)

    print("=" * 60)
    print(f"User: {result['user_id']}")
    print(f"Risk Tier: {result['risk_tier']}")
    print(f"\nSelected Offer:")
    print(f"  {result['offer']['description']}")
    print(f"  Cost: ${result['offer']['cost']}")
    print(f"  Success Probability: {result['offer']['success_prob']:.0%}")
    print(f"\nDelivery:")
    print(f"  Channel: {result['channel']}")
    print(f"  Time: {result['scheduled_time']}")
    print(f"\nApproval: {result['approval_status']}")
    print("\nWorkflow Log:")
    for log in result['workflow_log']:
        print(f"  • {log}")
    print("=" * 60)
