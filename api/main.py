"""
FastAPI service for churn intervention agent system.
Provides REST endpoints for triggering and managing interventions.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Churn Intervention Agent API",
    description="AI-powered retention intervention system for telecom subscribers",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response Models
class InterventionRequest(BaseModel):
    """Request model for creating an intervention."""
    user_id: str = Field(..., description="Subscriber ID")
    churn_score: float = Field(..., ge=0.0, le=1.0, description="Churn probability")
    priority: Optional[str] = Field("normal", description="Priority: low, normal, high, critical")


class OfferDetails(BaseModel):
    """Offer details in the intervention plan."""
    type: str
    description: str
    cost: float
    success_prob: float


class InterventionResponse(BaseModel):
    """Response model for intervention results."""
    intervention_id: str
    user_id: str
    risk_tier: str
    offer: OfferDetails
    channel: str
    scheduled_time: str
    approval_status: str
    created_at: datetime


class BatchInterventionRequest(BaseModel):
    """Request model for batch processing."""
    user_ids: List[str]
    churn_scores: Dict[str, float]
    auto_execute: bool = False


class HealthCheck(BaseModel):
    """Health check response."""
    status: str
    version: str
    timestamp: datetime


# In-memory store (in production, use a real database)
interventions_db = {}


@app.get("/", response_model=HealthCheck)
async def root():
    """Health check endpoint."""
    return HealthCheck(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.now()
    )


@app.post("/intervene", response_model=InterventionResponse)
async def create_intervention(
    request: InterventionRequest,
    background_tasks: BackgroundTasks
):
    """
    Create a personalized intervention for a high-risk user.

    Args:
        request: User ID and churn score

    Returns:
        Intervention plan with offer details, timing, and approval status
    """
    try:
        logger.info(f"Creating intervention for user {request.user_id} (churn: {request.churn_score:.2%})")

        # Mock workflow execution (replace with actual ChurnInterventionWorkflow)
        intervention_id = f"INT_{request.user_id}_{int(datetime.now().timestamp())}"

        # Simulated result
        result = {
            "user_id": request.user_id,
            "risk_tier": "high" if request.churn_score >= 0.7 else "medium",
            "offer": {
                "type": "data_bonus",
                "description": "25GB bonus data for 2 months + priority support",
                "cost": 30.0,
                "success_prob": 0.82
            },
            "channel": "in_app",
            "scheduled_time": "2024-03-30T18:30:00",
            "approval_status": "auto_approved" if request.churn_score >= 0.8 else "needs_review"
        }

        response = InterventionResponse(
            intervention_id=intervention_id,
            **result,
            created_at=datetime.now()
        )

        # Store in database
        interventions_db[intervention_id] = response.dict()

        # Schedule execution in background if auto-approved
        if result["approval_status"] == "auto_approved":
            background_tasks.add_task(execute_intervention, intervention_id)

        logger.info(f"Intervention {intervention_id} created successfully")
        return response

    except Exception as e:
        logger.error(f"Error creating intervention: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/intervene/batch")
async def batch_intervention(request: BatchInterventionRequest):
    """
    Process multiple users in batch.

    Args:
        request: List of user IDs and their churn scores

    Returns:
        Summary of created interventions
    """
    try:
        results = []

        for user_id in request.user_ids:
            churn_score = request.churn_scores.get(user_id, 0.0)

            if churn_score < 0.6:  # Skip low-risk users
                continue

            intervention = await create_intervention(
                InterventionRequest(user_id=user_id, churn_score=churn_score),
                BackgroundTasks()
            )
            results.append(intervention)

        return {
            "total_processed": len(request.user_ids),
            "interventions_created": len(results),
            "auto_approved": sum(1 for r in results if r.approval_status == "auto_approved"),
            "needs_review": sum(1 for r in results if r.approval_status == "needs_review"),
            "interventions": results
        }

    except Exception as e:
        logger.error(f"Error in batch processing: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/interventions/{intervention_id}")
async def get_intervention(intervention_id: str):
    """Retrieve details of a specific intervention."""
    if intervention_id not in interventions_db:
        raise HTTPException(status_code=404, detail="Intervention not found")

    return interventions_db[intervention_id]


@app.get("/interventions")
async def list_interventions(
    status: Optional[str] = None,
    limit: int = 50
):
    """List recent interventions with optional status filter."""
    results = list(interventions_db.values())

    if status:
        results = [r for r in results if r.get("approval_status") == status]

    return {
        "total": len(results),
        "interventions": results[:limit]
    }


@app.post("/interventions/{intervention_id}/approve")
async def approve_intervention(intervention_id: str):
    """Manually approve a pending intervention."""
    if intervention_id not in interventions_db:
        raise HTTPException(status_code=404, detail="Intervention not found")

    intervention = interventions_db[intervention_id]

    if intervention["approval_status"] != "needs_review":
        raise HTTPException(
            status_code=400,
            detail=f"Intervention is {intervention['approval_status']}, cannot approve"
        )

    intervention["approval_status"] = "approved"
    await execute_intervention(intervention_id)

    return {
        "message": "Intervention approved and scheduled for execution",
        "intervention_id": intervention_id
    }


@app.get("/metrics")
async def get_metrics():
    """Get system metrics for monitoring."""
    total = len(interventions_db)
    approved = sum(1 for i in interventions_db.values() if i.get("approval_status") == "auto_approved")
    pending = sum(1 for i in interventions_db.values() if i.get("approval_status") == "needs_review")

    return {
        "total_interventions": total,
        "auto_approved": approved,
        "pending_review": pending,
        "approval_rate": approved / total if total > 0 else 0
    }


async def execute_intervention(intervention_id: str):
    """
    Background task to execute the intervention.
    In production, this would:
    - Send SMS/email/push notification
    - Log to CRM system
    - Track delivery status
    """
    logger.info(f"Executing intervention {intervention_id}")
    # Simulate execution
    await asyncio.sleep(1)
    logger.info(f"Intervention {intervention_id} executed successfully")


if __name__ == "__main__":
    import uvicorn
    import asyncio

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
