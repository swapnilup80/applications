# NSE News and Price Moves
 
A local web app that takes the name of a stock listed on India's National Stock Exchange (NSE), finds its major recent news, and shows how the price moved in the trading session linked to each item.
 
## What you get
 
For each news item:
 
- the headline, linked to the article
- the percentage price change and whether it was positive or negative
- the date of the price movement and the closing price
- the Nifty 50 change for the same session
- a short summary and the tone of the news (positive, negative or neutral)
 
## How it works
 
A Gemini model acts as an agent and calls Python tools in a loop of at most 5 queries. Every query carries the full history of earlier replies, tool calls and tool results.
 
| Tool | Purpose |
|---|---|
| `find_symbol` | Finds the NSE ticker for the name you typed |
| `get_news` | Fetches news from the last 90 days (Google News RSS) |
| `get_price_reaction` | Calculates stock and Nifty 50 moves (Yahoo Finance) |
| `submit_report` | Returns the final report |
 
The model picks the order of the calls. Python calculates the price figures, not the model.
 
## Files
 
| File | Contents |
|---|---|
| `app.py` | Flask server, agent loop and tools |
| `index.html` | Web page |
| `requirements.txt` | Python packages |
 
Keep all three in the same folder.
 
## Run it locally
 
You need Python 3.10 or later, an internet connection and a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
 
1. Open a terminal in the project folder.
2. Create and activate a virtual environment.
 
   ```bash
   # macOS or Linux
   python3 -m venv .venv
   source .venv/bin/activate
 
   # Windows PowerShell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
 
3. Install the packages.
 
   ```bash
   pip install -r requirements.txt
   ```
 
4. Set your API key.
 
   ```bash
   # macOS or Linux
   export GEMINI_API_KEY="your-key"
 
   # Windows PowerShell
   $env:GEMINI_API_KEY="your-key"
   ```
 
5. Start the app.
 
   ```bash
   python app.py
   ```
 
6. Open <http://127.0.0.1:5000>, type a company name or NSE symbol (for example `Infosys` or `TCS`) and select **Analyse**.
 
Press `Ctrl+C` in the terminal to stop the app.
 
## Agent trace
 
The page shows only the result. The terminal shows each query with its full history, the model's short explanations, every tool call and result, and the final report.
 
To save the logs to a file:
 
```bash
python app.py 2> agent.log
```
 
## Settings
 
| Setting | Where | Default |
|---|---|---|
| Model | `LLM_MODEL` environment variable | `gemini-3.8-flash` |
| Query limit | `MAX_ITERATIONS` in `app.py` | 5 |
| Port | `app.run(port=...)` in `app.py` | 5000 |
 
## Reading the results
 
- News published after 3:30 pm IST, or on a non-trading day, is matched to the next session.
- The change is measured from the previous close. Items from the same session share the same figure.
- A price move does not show that the news caused it.
 
## Troubleshooting
 
| Problem | What to try |
|---|---|
| API key error | Set `GEMINI_API_KEY` in the same terminal that runs the app |
| Model not found | Set `LLM_MODEL` to a model your key can use |
| Rate limit or quota error | Wait, then retry; check your limits in AI Studio |
| No NSE match or no price data | Use the exact NSE symbol; upgrade with `pip install -U yfinance` |
| Port already in use | Change the port in `app.py` |
 
## Limitations
 
This is a project or demo app. It uses Flask's development server, and Yahoo Finance and Google News can change or limit access. It is not investment advice.
 