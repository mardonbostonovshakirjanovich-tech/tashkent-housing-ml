import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def generate_tashkent_housing_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic dataset of apartment prices in Tashkent."""
    rng = np.random.default_rng(seed)

    district_multipliers = {
        "Mirabad": 1.35,
        "Yakkasaray": 1.28,
        "Shaykhantahur": 1.20,
        "Mirzo-Ulugbek": 1.15,
        "Yunusabad": 1.10,
        "Chilanzar": 1.00,
        "Uchtepa": 0.92,
        "Almazar": 0.90,
        "Sergeli": 0.80,
    }
    districts = list(district_multipliers.keys())
    building_types = ["New Building", "Brick", "Panel"]
    type_multipliers = {"New Building": 1.22, "Brick": 1.10, "Panel": 1.00}

    chosen_districts = rng.choice(districts, size=n_samples)
    chosen_types = rng.choice(building_types, size=n_samples, p=[0.4, 0.35, 0.25])
    rooms = rng.choice([1, 2, 3, 4], size=n_samples, p=[0.25, 0.40, 0.25, 0.10])
    area_sqm = rooms * rng.uniform(22, 32, size=n_samples) + rng.normal(5, 4, size=n_samples)
    area_sqm = np.clip(np.round(area_sqm, 1), 28, 160)

    total_floors = rng.choice([4, 5, 9, 12, 16], size=n_samples)
    floor = np.array([rng.integers(1, tf + 1) for tf in total_floors])

    base_price_per_sqm = 1050.0  # USD
    noise = rng.normal(0, 6500, size=n_samples)

    prices = np.array([
        area_sqm[i]
        * base_price_per_sqm
        * district_multipliers[chosen_districts[i]]
        * type_multipliers[chosen_types[i]]
        + (1500 if 2 <= floor[i] <= total_floors[i] - 1 else -1500)
        + noise[i]
        for i in range(n_samples)
    ])
    prices = np.clip(np.round(prices, -2), 25000, 350000)

    return pd.DataFrame(
        {
            "district": chosen_districts,
            "building_type": chosen_types,
            "rooms": rooms,
            "area_sqm": area_sqm,
            "floor": floor,
            "total_floors": total_floors,
            "price_usd": prices,
        }
    )


def evaluate_model(name: str, y_true, y_pred) -> None:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{name:20s} | MAE: ${mae:,.0f} | RMSE: ${rmse:,.0f} | R²: {r2:.4f}")


def main() -> None:
    df = generate_tashkent_housing_data(n_samples=1200)
    print(f"Dataset shape: {df.shape}")
    print(df.head(), "\n")

    X = df.drop(columns=["price_usd"])
    y = df["price_usd"]

    cat_features = ["district", "building_type"]
    num_features = ["rooms", "area_sqm", "floor", "total_floors"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    }

    trained_pipelines = {}
    print("Model Evaluation Results:")
    print("-" * 65)
    for name, model in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        evaluate_model(name, y_test, preds)
        trained_pipelines[name] = pipe

    sample_apartment = pd.DataFrame(
        [
            {
                "district": "Yunusabad",
                "building_type": "New Building",
                "rooms": 3,
                "area_sqm": 85.0,
                "floor": 5,
                "total_floors": 9,
            }
        ]
    )
    predicted_price = trained_pipelines["Random Forest"].predict(sample_apartment)[0]
    print(f"\nSample prediction (Yunusabad, 3 rooms, 85 m², New Building): ${predicted_price:,.0f}")


if __name__ == "__main__":
    main()
