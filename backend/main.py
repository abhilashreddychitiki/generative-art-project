from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import torch
from diffusers import StableDiffusionPipeline
import io

# 1. Pydantic model for the request body to ensure the prompt is a string
class GenerateRequest(BaseModel):
    prompt: str

app = FastAPI(title="Generative Art API")

# 2. Load the Stable Diffusion model at startup
# This is resource-intensive and should only happen once.
pipe = None
try:
    # Check for CUDA availability for GPU acceleration
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Using a smaller, faster base model suitable for local deployment.
    # For higher quality, you could use models like "runwayml/stable-diffusion-v1-5"
    # or other custom models, but they require more VRAM.
    model_id = "stabilityai/stable-diffusion-2-1-base"
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    pipe = pipe.to(device)
    print(f"Stable Diffusion pipeline loaded successfully on device: {device}")
except Exception as e:
    print(f"Error loading Stable Diffusion model: {e}")
    # In a real application, you might have a fallback or a dedicated health check.

@app.get("/")
def read_root():
    return {"message": "Generative Art API is running"}

@app.post("/api/generate")
async def generate_image(request: GenerateRequest):
    if pipe is None:
        raise HTTPException(status_code=503, detail="Model is not available or failed to load.")
    try:
        print(f"Generating image for prompt: '{request.prompt}'")
        image = pipe(request.prompt).images[0]

        # 3. Save image to an in-memory buffer and return as a response
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        buffer.seek(0)

        return StreamingResponse(buffer, media_type="image/png")
    except Exception as e:
        print(f"An error occurred during image generation: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate image due to an internal error.")