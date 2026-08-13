import requests
import base64
from PIL import Image
import io
import numpy as np

OLLAMA_API_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llava:7b-v1.6-vicuna-q2_K" # Can be made configurable if needed

def convert_np_to_base64(np_array):
    """Converts a NumPy array (2D) to a Base64 string"""
    img = Image.fromarray(np_array)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return img_str

def call_ollama(prompt, image_b64, gnn_summary, organ_context="Brain"):
    """
    Calls the Ollama LLaVA model with the prompt, image, and GNN summary.
    """
    
    system_prompt = f"""
    You are a helpful radiologist's assistant. You will be given a 2D slice from a 3D medical scan of the {organ_context}.
    Your task is to answer questions about this image.

    To help you, a GNN (Graph Neural Network) has already analyzed the 3D scan and produced the following segmentation summary.
    Use this summary as a primary source of truth, even if the 2D slice isn't perfectly clear.

    --- GNN SUMMARY ---
    {gnn_summary}
    --- END SUMMARY ---

    Now, please answer the user's question based on the image and this summary.
    """

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": prompt,
            "images": [image_b64]
        }
    ]

    try:
        response = requests.post(
            OLLAMA_API_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False
            }
        )
        response.raise_for_status()
        ollama_response = response.json()
        
        return ollama_response['message']['content']

    except requests.exceptions.ConnectionError:
        return "Error: Could not connect to Ollama. Please make sure Ollama is running (`ollama run llava...`)"
    except Exception as e:
        return f"Error communicating with Ollama: {e}"
