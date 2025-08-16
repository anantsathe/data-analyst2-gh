---
title: Data Analyst Agent
emoji: 📊
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
license: mit
---

# Data Analyst Agent

A FastAPI-based data analysis agent that uses Claude (Anthropic's LLM) to automatically analyze data and generate visualizations based on natural language questions.

## API Usage

### Endpoint
`POST /api/`

### Example Request
```bash
curl -X POST "https://your-space-name.hf.space/api/" \
  -F "questions.txt=@questions.txt" \
  -F "data.csv=@data.csv"
```

The agent will automatically:
1. Read questions from questions.txt
2. Analyze uploaded data files
3. Generate Python code using Claude
4. Execute analysis with self-correction
5. Return results in JSON format

## Features

- 🤖 **AI-Powered**: Uses Claude for intelligent code generation
- 🔄 **Self-Correcting**: Automatically fixes errors up to 3 attempts
- 📊 **Visualization**: Generates charts as base64 PNG images
- 📁 **Multi-Format**: Supports CSV, Excel, and other data formats
- ⚡ **Fast**: Responds within 3-5 minutes for complex analyses

## Response Format

Returns JSON with requested analysis results, including:
- Statistical calculations
- Data insights
- Base64-encoded visualizations
- Custom metrics based on questions Configuration

Make sure to set the following environment variable in your Hugging Face Space settings:

- `CLAUDE_API_KEY`: Your Anthropic Claude API key

##