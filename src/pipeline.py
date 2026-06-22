"""Pipeline de predicción de ingresos por venta."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path


DATA_PATH = Path(__file__).parent.parent / "data" / "ventas.csv"
MODEL_PATH = Path(__file__).parent.parent / "models" / "modelo_ingresos.pkl"


def cargar_datos(path: str = None) -> pd.DataFrame:
    """Carga el CSV de ventas y devuelve un DataFrame."""
    path = path or DATA_PATH
    df = pd.read_csv(path)
    return df


def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina nulos y crea la columna de ingresos."""
    df = df.dropna(subset=["unidades", "precio_unitario"])
    df["ingresos"] = df["unidades"] * df["precio_unitario"]
    df["beneficio"] = df["ingresos"] - (df["unidades"] * df["coste_unitario"])
    df["margen"] = df["beneficio"] / df["ingresos"]
    df["fecha"] = pd.to_datetime(df["fecha"])
    df["mes"] = df["fecha"].dt.month
    return df


def preparar_features(df: pd.DataFrame) -> tuple:
    """Codifica variables categóricas y separa X e y."""
    le_cat = LabelEncoder()
    le_reg = LabelEncoder()
    le_can = LabelEncoder()

    df = df.copy()
    df["categoria_enc"] = le_cat.fit_transform(df["categoria"])
    df["region_enc"] = le_reg.fit_transform(df["region"])
    df["canal_enc"] = le_can.fit_transform(df["canal"])

    features = ["unidades", "precio_unitario", "coste_unitario", "mes",
                "categoria_enc", "region_enc", "canal_enc"]
    X = df[features]
    y = df["ingresos"]
    return X, y


def entrenar_modelo(X: pd.DataFrame, y: pd.Series) -> RandomForestRegressor:
    """Entrena un RandomForest y devuelve el modelo."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    modelo = RandomForestRegressor(n_estimators=100, random_state=42)
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    print(f"MAE:  {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"R²:   {r2_score(y_test, y_pred):.4f}")

    return modelo


def guardar_modelo(modelo: RandomForestRegressor, path: str = None) -> None:
    """Guarda el modelo entrenado en disco."""
    path = Path(path or MODEL_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, path)
    print(f"Modelo guardado en {path}")


def run() -> None:
    """Ejecuta el pipeline completo."""
    df = cargar_datos()
    df = limpiar_datos(df)
    X, y = preparar_features(df)
    modelo = entrenar_modelo(X, y)
    guardar_modelo(modelo)


if __name__ == "__main__":
    run()
