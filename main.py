from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
import requests
from bs4 import BeautifulSoup
import openai
import os

openai.api_key = os.getenv("OPENAI_API_KEY")  # Set in your environment

app = FastAPI()

class URLInput(BaseModel):
    url: HttpUrl

@app.post("/summarize-url")
def summarize_url(input: URLInput):
    try:
        # Step 1: Download page content
        response = requests.get(input.url, timeout=10)
        if response.status_code != 200:
            raise HTTPException(status_code=400, detail="Failed to fetch the URL")

        # Step 2: Extract main text using BeautifulSoup
        soup = BeautifulSoup(response.text, "html.parser")
        paragraphs = soup.find_all("p")
        text = " ".join(p.get_text() for p in paragraphs)

        if not text or len(text) < 200:
            raise HTTPException(status_code=400, detail="Not enough content to summarize")

        # Step 3: Summarize with OpenAI
        prompt = f"Summarize the following web article in plain English. Highlight key points and insights:\n\n{text[:4000]}"

        completion = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a helpful web researcher."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            max_tokens=500
        )

        summary = completion.choices[0].message.content.strip()

        return {
            "status": "success",
            "summary": summary,
            "fullText": text[:2000]  # optional: return trimmed original content
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
