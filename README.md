# RAG Chatbot

Simple RAG chatbot built with Streamlit, LangChain, and Groq.

## Run Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## Deploy to Azure

### Step 1: Create Azure Web App
1. Go to Azure Portal
2. Create a new **Web App**
3. Select **Python 3.11** as runtime

### Step 2: Configure Environment Variable
In Azure Web App → Configuration → Application Settings:
- Add: `GROQ_API_KEY` = your_groq_api_key

### Step 3: Configure Startup Command
In Azure Web App → Configuration → General Settings:
- Startup Command: `python -m streamlit run app.py --server.port 8000 --server.address 0.0.0.0`

### Step 4: Deploy
Option A - GitHub (Recommended):
1. Push code to GitHub
2. In Azure → Deployment Center → Connect to GitHub repo

Option B - VS Code:
1. Install Azure extension
2. Right-click on project → Deploy to Web App

Option C - Azure CLI:
```bash
az webapp up --name your-app-name --resource-group your-rg --runtime "PYTHON:3.11"
```

## Usage
1. Upload a PDF file
2. Ask questions about the content
3. Get AI-powered answers!
