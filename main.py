from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from typing import Optional, List
from ibm_watson import AssistantV2
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# IBM Watson config
IBM_API_KEY = os.getenv("IBM_API_KEY")
IBM_URL = os.getenv("IBM_URL")
IBM_ASSISTANT_ID = os.getenv("IBM_ASSISTANT_ID")


if not all([IBM_API_KEY, IBM_URL, IBM_ASSISTANT_ID]):
    raise ValueError("IBM Watson credentials are missing in .env file")

authenticator = IAMAuthenticator(IBM_API_KEY)
assistant = AssistantV2(
    version='2021-06-14',
    authenticator=authenticator
)
assistant.set_service_url(IBM_URL)

# FastAPI setup
app = FastAPI(title="AI Recipe Assistant")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
templates = Jinja2Templates(directory="templates")

class RecipeRequest(BaseModel):
    query: str = Field(..., min_length=1)
    diet_preference: Optional[str]
    cuisine_type: Optional[str]

class LearningResource(BaseModel):
    title: str
    url: str
    type: str

class RecipeResponse(BaseModel):
    recipe: str
    image_url: str
    learning_resources: List[LearningResource]

def get_learning_resources(recipe_name: str) -> list:
    return [
        {
            "title": f"Master the Art of {recipe_name}",
            "url": f"https://cooking-school.example.com/learn/{recipe_name.lower().replace(' ', '-')}",
            "type": "video"
        },
        {
            "title": f"Tips and Tricks for Perfect {recipe_name}",
            "url": f"https://recipes.example.com/tips/{recipe_name.lower().replace(' ', '-')}",
            "type": "article"
        }
    ]

def get_watson_response(prompt: str) -> str:
    try:
        # Start a new session
        session = assistant.create_session(assistant_id=IBM_ASSISTANT_ID).get_result()
        session_id = session["session_id"]

        # Send the prompt
        response = assistant.message(
            assistant_id=IBM_ASSISTANT_ID,
            session_id=session_id,
            input={'message_type': 'text', 'text': prompt}
        ).get_result()

        # Extract and return response text
        generic = response['output'].get('generic', [])
        if generic:
            return generic[0].get('text', 'No response text received from Watson.')
        else:
            raise ValueError("No valid response from IBM Watson Assistant.")
    except Exception as e:
        logger.error(f"Watson error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

def generate_recipe(query: str, diet_preference: Optional[str] = None, cuisine_type: Optional[str] = None) -> dict:
    logger.info(f"Generating recipe for: {query} | Diet: {diet_preference} | Cuisine: {cuisine_type}")

    prompt = f"Create a detailed recipe for {query}"
    if diet_preference:
        prompt += f" that is {diet_preference}"
    if cuisine_type:
        prompt += f" in {cuisine_type} style"
    prompt += "\n\nInclude:\n- Description\n- Ingredients\n- Instructions\n- Tips\n- Nutritional Information\nFormat in markdown."

    recipe_text = get_watson_response(prompt)

    return {
        "recipe": recipe_text,
        "image_url": "",  # Watson doesn't support image generation
        "learning_resources": get_learning_resources(query)
    }

@app.post("/recipe", response_model=RecipeResponse)
async def get_recipe(request: RecipeRequest):
    logger.info(f"Received recipe request: {request}")
    try:
        result = generate_recipe(request.query, request.diet_preference, request.cuisine_type)
        return result
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        return JSONResponse(status_code=500, content={"detail": str(e)})

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
