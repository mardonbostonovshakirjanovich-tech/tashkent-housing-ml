# Tashkent Housing Price Predictor

End-to-end Machine Learning project that analyzes real estate data and predicts apartment prices in Tashkent based on district, area, room count, floor, and building type.

## Tech Stack
- **Python 3**
- **Pandas & NumPy** — Data generation, cleaning, and feature engineering
- **Scikit-learn** — Linear Regression & Random Forest Regressor
- **Matplotlib / Seaborn** — Exploratory Data Analysis & model evaluation

## Features
- Synthetic dataset mirroring Tashkent real estate pricing trends (districts: Yunusabad, Mirabad, Chilanzar, Shaykhantahur, Mirzo-Ulugbek, Sergeli, etc.)
- Train/test split, categorical encoding (`OneHotEncoder`), and feature scaling pipeline
- Model comparison using **MAE**, **RMSE**, and **R² score**
- Sample price prediction function for new apartments

## How to Run
```bash
pip install -r requirements.txt
python train.py
