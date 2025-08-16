#!/usr/bin/env python3
"""
Entry point for Hugging Face Spaces deployment
This file is required for HF Spaces to recognize the app
"""

from main import app
import uvicorn
import os

if __name__ == "__main__":
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=port,
        timeout_keep_alive=300,
        timeout_notify=300
    )
