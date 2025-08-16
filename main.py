import os
import json
import base64
import io
import tempfile
import traceback
import re
from typing import Dict, Any, List
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from anthropic import Anthropic
import uvicorn
from pathlib import Path
import logging
from fastapi.encoders import jsonable_encoder
from bs4 import BeautifulSoup
import requests
from scipy import stats
import duckdb

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Data Analyst Agent", version="1.0.0")

# Anthropic credentials
ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"
ANTHROPIC_API_KEY = os.getenv("CLAUDE_API_KEY")

# Initialize Anthropic client
client = Anthropic(api_key=ANTHROPIC_API_KEY)


class DataAnalystAgent:
    def __init__(self):
        self.max_retries = 3
        self.temp_dir = tempfile.mkdtemp()

    def read_questions_file(self, questions_content: str) -> str:
        return questions_content.strip()

    def load_data_files(self, files: List[UploadFile]) -> Dict[str, Any]:
        """Load uploaded files into DataFrames or store as binary."""
        data_files = {}
        for file in files:
            if file.filename and not file.filename.lower().endswith(".txt"):
                content = file.file.read()
                file_path = os.path.join(self.temp_dir, file.filename)
                with open(file_path, 'wb') as f:
                    f.write(content)

                if file.filename.endswith('.csv'):
                    try:
                        df = pd.read_csv(file_path)
                        data_files[file.filename] = {
                            'type': 'csv', 'data': df, 'path': file_path
                        }
                    except Exception as e:
                        logger.error(f"Error reading CSV {file.filename}: {e}")

                elif file.filename.endswith(('.xlsx', '.xls')):
                    try:
                        df = pd.read_excel(file_path)
                        data_files[file.filename] = {
                            'type': 'excel', 'data': df, 'path': file_path
                        }
                    except Exception as e:
                        logger.error(f"Error reading Excel {file.filename}: {e}")

                else:
                    data_files[file.filename] = {'type': 'binary', 'path': file_path}
        return data_files

    def _extract_code_block(self, text: str) -> str:
        """Extract Python code block from Claude's response."""
        match = re.search(r"```python(.*?)```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return text.strip()

    def generate_analysis_code(self, questions: str, data_info: Dict[str, Any]) -> str:
        """Generate Python analysis code using Claude with optional web scraping."""
        data_summary = {}
        for filename, info in data_info.items():
            if info['type'] in ['csv', 'excel']:
                df = info['data']
                data_summary[filename] = {
                    'shape': df.shape,
                    'columns': df.columns.tolist(),
                    'dtypes': df.dtypes.astype(str).to_dict(),
                    'head': df.head().to_dict()
                }

        scraping_allowed = not bool(data_info)



        if scraping_allowed:
            instructions = """
You are a Python data analyst. 
- If the question includes a URL, use `requests` + `BeautifulSoup` to scrape tables.
- If the question references `.parquet` files or `s3://` paths, use DuckDB (`duckdb`) to query them directly.
- Use pandas for further analysis and matplotlib for plots.
Allowed libraries: pandas, numpy, matplotlib, seaborn, io, base64, requests, bs4, lxml, duckdb.
Do NOT use selenium or async tools.
"""
        else:
            instructions = """
You are a Python data analyst. 
- Use pandas and numpy for data analysis, matplotlib for plots. 
- If parquet or s3 paths are referenced, use DuckDB.
Allowed libraries: pandas, numpy, matplotlib, seaborn, io, base64, duckdb.
"""

        prompt = f"""{instructions}
- Use only the exact column names from the dataset(s) — no guessing.
- Handle cases where a column may not exist with a safe check.
- Return a variable named `result` containing the final JSON-compatible dictionary.
- Encode all plots to base64 strings under 100KB.
- If using DuckDB and parsing `date_of_registration`, note it is in 'DD-MM-YYYY' format.
- Always use STRPTIME(date_of_registration, '%d-%m-%Y') to convert it to DATE.
- Do NOT cast directly with DATE(), it will fail.
- Allowed libraries: pandas, numpy, matplotlib, seaborn, io, base64, duckdb.

Questions:
{questions}

Dataset summary:
{json.dumps(data_summary, indent=2, default=str)}
"""
        try:
            response = client.messages.create(
                model=ANTHROPIC_MODEL,
                max_tokens=4000,
                messages=[{"role": "user", "content": prompt}]
            )
            return self._extract_code_block(response.content[0].text)
        except Exception as e:
            logger.error(f"Error generating code with Claude: {e}")
            raise

    def execute_analysis_code(self, code: str, data_files: Dict[str, Any]) -> Dict[str, Any]:
        """Execute generated analysis code and return results."""
        exec_globals = {
            'pd': pd, 'np': np, 'plt': plt, 'sns': sns,
            'base64': base64, 'io': io, 'json': json,
            'requests': requests, 'BeautifulSoup': BeautifulSoup,
            'duckdb': duckdb
        }

        for filename, info in data_files.items():
            if info['type'] in ['csv', 'excel']:
                var_name = f"df_{Path(filename).stem.replace('-', '_').replace(' ', '_')}"
                exec_globals[var_name] = info['data']

        try:
            exec(code, exec_globals)
            for var_name in ['result', 'output', 'answer', 'response', 'final_result']:
                if var_name in exec_globals:
                    return exec_globals[var_name]
            logger.warning("No result variable found in executed code.")
            return {}
        except Exception as e:
            logger.error(f"Error executing code: {e}")
            logger.error(f"Code was: {code}")
            raise

    def fix_code_with_claude(self, code: str, error: str, questions: str, data_info: Dict[str, Any]) -> str:
        """Ask Claude to fix broken analysis code."""
        prompt = f"""
The following Python code has an error. Fix it.

Questions:
{questions}

Code:
{code}

Error:
{error}
"""
        try:
            response = client.messages.create(
                model=ANTHROPIC_MODEL,
                max_tokens=4000,
                messages=[{"role": "user", "content": prompt}]
            )
            return self._extract_code_block(response.content[0].text)
        except Exception as e:
            logger.error(f"Error fixing code with Claude: {e}")
            raise
    
    def analyze_data(self, questions: str, data_files: Dict[str, Any]) -> Dict[str, Any]:
        """Self-correcting analysis execution loop."""
        last_error = None
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Analysis attempt {attempt + 1}")
                if attempt == 0:
                    code = self.generate_analysis_code(questions, data_files)
                else:
                    code = self.fix_code_with_claude(code, str(last_error), questions, data_files)

                logger.info(f"Generated code preview: {code[:200]}...")
                result = self.execute_analysis_code(code, data_files)

                # Enforce image size < 100KB
                for k, v in result.items():
                    if isinstance(v, str):
                        # catch old convention (_chart, _graph) OR any data URI
                        if (k.lower().endswith("_chart") or 
                            k.lower().endswith("_graph") or 
                            v.startswith("data:image")):
                            size_bytes = len(v.encode())
                            if size_bytes > 100_000:
                                logger.warning(f"{k} image > 100KB ({size_bytes} bytes), clearing value.")
                                result[k] = ""

                if result:
                    return result
                else:
                    raise Exception("No result returned from analysis.")
            except Exception as e:
                last_error = e
                logger.error(f"Attempt {attempt + 1} failed: {e}")
                if attempt == self.max_retries - 1:
                    return {}
        return {}
 
# Initialize agent
agent = DataAnalystAgent()


@app.post("/api/")
async def analyze_data_endpoint(files: List[UploadFile] = File(...)):
    """Generic API endpoint for all question types."""
    try:
        logger.info(f"Received {len(files)} files")

        # Extract .txt file (flexible naming)
        questions_content = ""
        other_files = []
        for file in files:
            if file.filename.lower().endswith(".txt"):
                questions_content = (await file.read()).decode("utf-8")
            else:
                file_content = await file.read()
                file.file = io.BytesIO(file_content)
                other_files.append(file)

        if not questions_content:
            raise HTTPException(status_code=400, detail="A question text file (.txt) is required")

        logger.info(f"Questions length: {len(questions_content)} chars")

        # Load data
        questions = agent.read_questions_file(questions_content)
        data_files = agent.load_data_files(other_files)
        logger.info(f"Loaded {len(data_files)} data files")

        # Run analysis
        result = agent.analyze_data(questions, data_files)
        result_json = jsonable_encoder(result)

        if not result_json or not isinstance(result_json, dict):
            raise HTTPException(status_code=500, detail="No valid result generated")

        logger.info(f"Returning keys: {list(result_json.keys())}")
        return JSONResponse(content=result_json)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    return {"message": "Data Analyst Agent is running", "status": "healthy"}


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "anthropic_api_key": "configured" if ANTHROPIC_API_KEY else "missing",
        "model": ANTHROPIC_MODEL
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)), timeout_keep_alive=300)
