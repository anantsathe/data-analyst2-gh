import os
import io
import json
import base64
import io
import tempfile
import traceback
import re
from typing import Dict, Any, List
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import JSONResponse
import pandas as pd
import matplotlib
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")  # HF-safe cache dir
matplotlib.use('Agg')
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
import duckdb

# ---------------- Logging ----------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------- FastAPI ----------------
app = FastAPI(title="Data Analyst Agent", version="1.1.0")

# ---------------- Anthropic ----------------
ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"
ANTHROPIC_API_KEY = os.getenv("CLAUDE_API_KEY")
client = Anthropic(api_key=ANTHROPIC_API_KEY)

# ---------------- Utilities ----------------
def stem_to_varname(stem: str) -> str:
    return f"df_{re.sub(r'[^0-9a-zA-Z_]', '_', stem.lower())}"

class DataAnalystAgent:
    def __init__(self):
        self.max_retries = 3
        self.temp_dir = tempfile.mkdtemp()

    def read_questions_file(self, questions_content: str) -> str:
        return questions_content.strip()

    def load_data_files(self, files: List[UploadFile]) -> Dict[str, Any]:
        """Load uploaded files into memory (avoid paths) and return mapping."""
        data_files: Dict[str, Any] = {}
        for file in files:
            if not file.filename or file.filename.lower().endswith(".txt"):
                continue

            # Read bytes from UploadFile (pointer already set to BytesIO by endpoint)
            content = file.file.read() if hasattr(file, "file") else b""
            if not content:
                logger.warning(f"No content read for {file.filename}")

            suffix = Path(file.filename).suffix.lower()
            try:
                if suffix == ".csv":
                    df = pd.read_csv(io.BytesIO(content))
                    data_files[file.filename] = {"type": "csv", "data": df}
                elif suffix in (".xlsx", ".xls"):
                    df = pd.read_excel(io.BytesIO(content))
                    data_files[file.filename] = {"type": "excel", "data": df}
                else:
                    data_files[file.filename] = {"type": "binary", "data": content}
            except Exception as e:
                logger.error(f"Failed to load {file.filename}: {e}")
        return data_files

    def _extract_code_block(self, text: str) -> str:
        m = re.search(r"```python(.*?)```", text, re.DOTALL)
        return m.group(1).strip() if m else text.strip()

    def generate_analysis_code(self, questions: str, data_info: Dict[str, Any]) -> str:
        """Generate Python analysis code (with strict dataset usage rules)."""
        # Prepare a concise catalog of uploaded DataFrames (names + schema)
        data_summary = {}
        df_catalog_lines = []
        for filename, info in data_info.items():
            if info["type"] in ["csv", "excel"]:
                df = info["data"]
                stem = Path(filename).stem
                var_name = stem_to_varname(stem)
                data_summary[filename] = {
                    "shape": df.shape,
                    "columns": df.columns.tolist(),
                    "dtypes": df.dtypes.astype(str).to_dict(),
                    "head": df.head(3).to_dict(),
                    "var_name": var_name,
                }
                df_catalog_lines.append(
                    f"- {var_name} (from {filename}) columns={df.columns.tolist()} shape={df.shape}"
                )

        have_local_data = any(v.get("type") in ["csv", "excel"] for v in data_info.values())

        if have_local_data:
            instructions = f"""
You are a Python data analyst.
HARD CONSTRAINTS (files were uploaded):
- Use ONLY the uploaded DataFrames listed below. They are already loaded as variables in the environment.
- DO NOT call pd.read_csv/pd.read_excel on filenames that were uploaded; instead use the provided DataFrame variables.
- DO NOT query any external sources (no S3, no HTTP URLs, no DuckDB read_parquet) because local files are present.
- If you need grouped stats/plots, compute from the provided DataFrames.
Uploaded DataFrames available:
{chr(10).join(df_catalog_lines) if df_catalog_lines else "- (none)"}
Plotting:
- Use matplotlib/seaborn.
- If a color is explicitly requested in the question, apply it.
- Keep images compact so base64 < 100kB. Use small figure size and dpi≈100.
Return a single dict variable named `result` with JSON-serializable values.
Encode plots to base64 strings (PNG), optionally with a data URI prefix if the question requires.
"""
        else:
            instructions = """
You are a Python data analyst.
If the question includes a URL, use requests + BeautifulSoup to scrape.
If the question references parquet/S3 paths and NO dataset is uploaded, you may use DuckDB to query them.
Otherwise use pandas/numpy/matplotlib.
Plotting: keep images compact so base64 < 100kB (small figure size, dpi≈100).
Return a single dict variable named `result` with JSON-serializable values.
"""

        prompt = f"""{instructions}
Questions:
{questions}
Dataset summary:
{json.dumps(data_summary, indent=2, default=str)}
"""
        try:
            response = client.messages.create(
                model=ANTHROPIC_MODEL,
                max_tokens=4000,
                messages=[{"role": "user", "content": prompt}],
            )
            return self._extract_code_block(response.content[0].text)
        except Exception as e:
            logger.error(f"Error generating code with Claude: {e}")
            raise

    def execute_analysis_code(self, code: str, data_files: Dict[str, Any]) -> Dict[str, Any]:
        """Execute generated code with guardrails for file/dataset usage and image-size clamping."""
        # Build mapping: uploaded base name -> DataFrame
        uploaded_dfs: Dict[str, pd.DataFrame] = {}
        varname_to_df: Dict[str, pd.DataFrame] = {}
        for filename, info in data_files.items():
            if info["type"] in ["csv", "excel"]:
                df = info["data"]
                basename = Path(filename).name
                uploaded_dfs[basename] = df
                var_name = stem_to_varname(Path(filename).stem)
                varname_to_df[var_name] = df

        # Monkey-patch pandas readers to return uploaded DataFrames by basename
        _orig_read_csv = pd.read_csv
        _orig_read_excel = pd.read_excel

        def _patched_read_csv(arg, *a, **kw):
            try:
                if isinstance(arg, (str, os.PathLike)):
                    bn = os.path.basename(str(arg))
                    if bn in uploaded_dfs:
                        logger.info(f"pd.read_csv intercepted for uploaded file: {bn}")
                        return uploaded_dfs[bn].copy()
            except Exception:
                pass
            return _orig_read_csv(arg, *a, **kw)

        def _patched_read_excel(arg, *a, **kw):
            try:
                if isinstance(arg, (str, os.PathLike)):
                    bn = os.path.basename(str(arg))
                    if bn in uploaded_dfs:
                        logger.info(f"pd.read_excel intercepted for uploaded file: {bn}")
                        return uploaded_dfs[bn].copy()
            except Exception:
                pass
            return _orig_read_excel(arg, *a, **kw)

        pd.read_csv = _patched_read_csv
        pd.read_excel = _patched_read_excel

        # Optionally block external DuckDB queries when local files exist
        have_local_data = len(uploaded_dfs) > 0
        _orig_duckdb_sql = duckdb.sql

        def _patched_duckdb_sql(q, *a, **kw):
            if have_local_data and isinstance(q, str):
                q_lower = q.lower()
                if "s3://" in q_lower or "read_parquet" in q_lower or "http://" in q_lower or "https://" in q_lower:
                    raise RuntimeError(
                        "External data queries are disabled because files were uploaded. "
                        "Use the provided DataFrame variables instead."
                    )
            return _orig_duckdb_sql(q, *a, **kw)

        duckdb.sql = _patched_duckdb_sql

        # Execution globals (inject DataFrames with stable names)
        exec_globals = {
            "pd": pd, "np": np, "plt": plt, "sns": sns,
            "base64": base64, "io": io, "json": json,
            "requests": requests, "BeautifulSoup": BeautifulSoup,
            "duckdb": duckdb,
        }
        # Also inject each df_* variable for convenience
        exec_globals.update(varname_to_df)

        try:
            logger.info(f"Executing generated code ({len(code)} chars)...")
            exec(code, exec_globals)

            # Prefer these variable names for result
            for var_name in ["result", "output", "answer", "response", "final_result"]:
                if var_name in exec_globals and isinstance(exec_globals[var_name], dict):
                    result = exec_globals[var_name]
                    break
            else:
                logger.warning("No result variable found in executed code.")
                return {}

            # Clamp any image-like field to <100 kB
            for k, v in list(result.items()):
                if isinstance(v, str):
                    key_l = k.lower()
                    looks_image = (
                        v.startswith("data:image") or
                        any(sfx in key_l for sfx in ["_chart", "_graph", "_plot", "_image", "_figure"])
                    )
                    if looks_image and len(v.encode("utf-8")) > 100_000:
                        logger.warning(f"{k}: image >100kB ({len(v.encode('utf-8'))} bytes) — clearing.")
                        result[k] = ""

            return result

        except Exception as e:
            logger.error(f"Error executing code: {e}")
            logger.error(f"Code was: {code}")
            raise
        finally:
            # Restore duckdb.sql to avoid side effects on next request (same process)
            duckdb.sql = _orig_duckdb_sql
            pd.read_csv = _orig_read_csv
            pd.read_excel = _orig_read_excel

    def fix_code_with_claude(self, code: str, error: str, questions: str, data_info: Dict[str, Any]) -> str:
        prompt = f"""
The following Python code errored. Fix it. Use ONLY the uploaded DataFrames if any were provided,
do NOT read external data or hit S3/HTTP when local files exist.
Questions:
{questions}
Code:
{code}
Error:
{error}
"""
        try:
            response = client.messages.create(
                model=ANTHROPIC_MODEL, max_tokens=4000,
                messages=[{"role": "user", "content": prompt}]
            )
            return self._extract_code_block(response.content[0].text)
        except Exception as e:
            logger.error(f"Error fixing code with Claude: {e}")
            raise

    def analyze_data(self, questions: str, data_files: Dict[str, Any]) -> Dict[str, Any]:
        last_error = None
        code = ""
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Analysis attempt {attempt + 1}")
                if attempt == 0:
                    code = self.generate_analysis_code(questions, data_files)
                else:
                    code = self.fix_code_with_claude(code, str(last_error), questions, data_files)

                logger.info(f"Generated code preview: {code[:240]}...")
                result = self.execute_analysis_code(code, data_files)
                if result:
                    return result
                raise Exception("No result returned from analysis.")
            except Exception as e:
                last_error = e
                logger.error(f"Attempt {attempt + 1} failed: {e}")
                if attempt == self.max_retries - 1:
                    return {}
        return {}

# ---------------- App wiring ----------------
agent = DataAnalystAgent()

@app.post("/api/")
async def analyze_data_endpoint(request: Request):
    import logging
    logging.info("Request received.")
    try:
        form = await request.form()
        questions_content = ""
        other_files = []
        files_received = []
        for key in form.keys():
            value = form[key]
            # In Hugging Face Spaces (Gradio), larger files MAY come as SpooledTemporaryFile, or as bytes under key if not parsed
            if hasattr(value, "read") and hasattr(value, "filename"):
                files_received.append(value)
                content = await value.read()
                value.file = io.BytesIO(content)
                value.file.seek(0)
                # Identify question file by key or filename
                if (hasattr(value, "filename") and value.filename.lower().endswith(".txt")) or key.lower().endswith(".txt"):
                    questions_content = content.decode("utf-8", errors="ignore")
                else:
                    other_files.append(value)
            # Rare case: file sent as raw bytes under field
            elif isinstance(value, (bytes, bytearray)) and key.lower().endswith('.txt'):
                questions_content = value.decode("utf-8", errors="ignore")
            elif isinstance(value, (bytes, bytearray)):
                # It's some other file type
                # You may need to wrap it as a BytesIO object and give a fake filename if needed
                fake_file = io.BytesIO(value)
                fake_file.filename = key  # Give a filename property
                other_files.append(fake_file)
        logging.info(f"Received {len(files_received)} files")
        if not questions_content:
            raise HTTPException(status_code=400, detail="A question text file (.txt) is required")
        logging.info(f"Questions length: {len(questions_content)} chars")
        questions = agent.read_questions_file(questions_content)
        data_files = agent.load_data_files(other_files)
        logging.info(f"Loaded {len(data_files)} data files: {list(data_files.keys())}")
        result = agent.analyze_data(questions, data_files)
        result_json = jsonable_encoder(result)
        if not result_json or not isinstance(result_json, dict):
            raise HTTPException(status_code=500, detail="No valid result generated")
        logging.info(f"Returning keys: {list(result_json.keys())}")
        return JSONResponse(content=result_json)
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Unexpected error: {e}")
        logging.error(traceback.format_exc())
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