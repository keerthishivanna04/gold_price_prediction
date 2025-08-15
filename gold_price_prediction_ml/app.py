from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import requests
from datetime import datetime, date as date_cls
import json
import os

app = Flask(__name__)

DATA_PATH = os.path.join(os.path.dirname(__file__), "gold_usd_history.csv")
hist = pd.read_csv(DATA_PATH, parse_dates=["Date"]).sort_values("Date")
hist['t'] = (hist['Date'] - hist['Date'].min()).dt.days
hist['sinY'] = np.sin(2*np.pi*hist['t']/365.25)
hist['cosY'] = np.cos(2*np.pi*hist['t']/365.25)

# Train simple model on startup
X = hist[['t','sinY','cosY']].values
y = hist['USD_Price'].values
model = LinearRegression().fit(X, y)

def get_usd_inr_for_date(d: datetime.date) -> float:
    """Use Frankfurter API to fetch USD→INR for a given date.
    If date is in the future, fall back to latest. Returns 83.0 if API not reachable."""
    try:
        if d > date_cls.today():
            url = "https://api.frankfurter.app/latest?from=USD&to=INR"
        else:
            url = f"https://api.frankfurter.app/{d.isoformat()}?from=USD&to=INR"
        r = requests.get(url, timeout=8)
        r.raise_for_status()
        rate = float(r.json()['rates']['INR'])
        return rate
    except Exception:
        return 83.0

def predict_usd_for_date(d: datetime.date) -> float:
    t = (pd.Timestamp(d) - hist['Date'].min()).days
    x = np.array([[t, np.sin(2*np.pi*t/365.25), np.cos(2*np.pi*t/365.25)]])
    return float(model.predict(x)[0])

@app.route('/', methods=['GET','POST'])
def index():
    result = None
    picked_date = None
    status = None
    rate_used = None
    if request.method == 'POST':
        ds = request.form.get('date')
        try:
            picked_date = datetime.strptime(ds, '%Y-%m-%d').date()
            today = date_cls.today()
            status = 'past' if picked_date < today else ('future' if picked_date > today else 'today')
            usd = predict_usd_for_date(picked_date)
            rate_used = get_usd_inr_for_date(picked_date)
            inr = usd * rate_used
            result = {
                'date': picked_date.isoformat(),
                'usd': round(usd,2),
                'rate': round(rate_used,4),
                'inr': round(inr,2),
                'status': status
            }
        except Exception as e:
            result = {'error': f'Invalid date: {e}'}

    # Provide last 365 days to chart
    last = hist.tail(365)
    chart_dates = last['Date'].dt.strftime('%Y-%m-%d').tolist()
    chart_values = [round(v,2) for v in last['USD_Price'].tolist()]
    return render_template('index.html',
                           result=result,
                           chart_dates=json.dumps(chart_dates),
                           chart_values=json.dumps(chart_values))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json(force=True)
    ds = data.get('date')
    picked_date = datetime.strptime(ds, '%Y-%m-%d').date()
    usd = predict_usd_for_date(picked_date)
    rate = get_usd_inr_for_date(picked_date)
    return jsonify({
        'date': picked_date.isoformat(),
        'usd': round(usd,2),
        'rate': round(rate,4),
        'inr': round(usd*rate,2)
    })

if __name__ == '__main__':
    app.run(debug=True)
