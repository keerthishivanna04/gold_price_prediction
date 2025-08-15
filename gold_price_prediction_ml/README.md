# Gold Price — Date‑Only Predictor (Past + Today + Future)
- User inputs only a date.
- App predicts USD gold price for that date using a simple seasonal regression trained at startup.
- Fetches USD→INR for that date via Frankfurter API (latest for future).
- Converts and displays INR price.
- Shows a chart of the last 12 months and marks your chosen date if visible.

## Run
```bash
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:5000

> Requires internet for exchange rates. Falls back to 83.0 INR/USD if API fails.
