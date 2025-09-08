from fastapi import FastAPI

app = FastAPI(title="Generative Art API")

@app.get("/")
def read_root():
    return {"message": "Generative Art API is running"}

