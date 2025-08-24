import os
import logging
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from dotenv import load_dotenv
import openai

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database Configuration
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL environment variable is required")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Database Models
class PRSummary(Base):
    __tablename__ = "pr_summaries"
    
    id = Column(Integer, primary_key=True, index=True)
    original_description = Column(Text, nullable=False)
    summarized_description = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    ai_model_used = Column(String(100))

# Create tables automatically
Base.metadata.create_all(bind=engine)

# Pydantic Models
class PRSummarizeRequest(BaseModel):
    description: str = Field(..., min_length=1, description="PR description to summarize")

class PRSummarizeResponse(BaseModel):
    original_description: str
    summarized_description: str
    ai_model_used: str
    timestamp: datetime

# Azure OpenAI Configuration
class AzureOpenAIConfig:
    def __init__(self):
        self.api_key = os.getenv("AZURE_OPENAI_API_KEY")
        self.endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        self.api_version = os.getenv("AZURE_OPENAI_API_VERSION")
        self.model = os.getenv("AZURE_OPENAI_MODEL")
        self.engine = os.getenv("AZURE_OPENAI_ENGINE")
        self.temperature = float(os.getenv("AZURE_OPENAI_TEMPERATURE", 0.0))
        
        # Validate required configurations
        if not all([self.api_key, self.endpoint, self.api_version, self.model]):
            raise ValueError("Missing required Azure OpenAI configuration")
        
        # Configure OpenAI client for Azure
        openai.api_type = "azure"
        openai.api_key = self.api_key
        openai.api_base = self.endpoint
        openai.api_version = self.api_version

# Initialize Azure OpenAI
azure_config = AzureOpenAIConfig()

# FastAPI App
app = FastAPI(
    title="PR Summarizer Microservice",
    description="A microservice to summarize PR descriptions using Azure OpenAI",
    version="1.0.0"
)

# Database Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Summarization Service
class SummarizationService:
    @staticmethod
    def summarize_pr_description(description: str) -> str:
        """Summarize PR description using Azure OpenAI"""
        try:
            prompt = f"""
            Please provide a concise summary of the following Pull Request description. 
            Focus on the main changes, purpose, and key technical details:

            {description}

            Summary:
            """
            
            response = openai.ChatCompletion.create(
                deployment_id=azure_config.engine,  # Use deployment_id instead of engine
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that summarizes pull request descriptions concisely and accurately."},
                    {"role": "user", "content": prompt}
                ],
                temperature=azure_config.temperature,
                max_tokens=500
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error in OpenAI summarization: {str(e)}")
            raise HTTPException(status_code=500, detail="Failed to generate summary")

# API Endpoints
@app.post("/summarize", response_model=PRSummarizeResponse)
async def summarize_pr(
    request: PRSummarizeRequest,
    db: Session = Depends(get_db)
):
    """
    Summarize a PR description using Azure OpenAI
    """
    try:
        logger.info(f"Received summarization request for description of length: {len(request.description)}")
        
        # Generate summary
        summarized_text = SummarizationService.summarize_pr_description(request.description)
        
        # Save to database
        pr_summary = PRSummary(
            original_description=request.description,
            summarized_description=summarized_text,
            ai_model_used=azure_config.model
        )
        
        db.add(pr_summary)
        db.commit()
        db.refresh(pr_summary)
        
        logger.info(f"Successfully created summary with ID: {pr_summary.id}")
        
        return PRSummarizeResponse(
            original_description=request.description,
            summarized_description=summarized_text,
            ai_model_used=azure_config.model,
            timestamp=pr_summary.created_at
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in summarize_pr: {str(e)}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")

# Health Check
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "pr-summarizer"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)