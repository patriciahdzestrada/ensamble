import matplotlib.pyplot as plt
import pandas as pd
import json 
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC


def _graficar_importancia(pipeline: Pipeline, nombre_modelo: str) -> None:
    """Grafica importancias si el estimador final expone feature_importances_."""
    estimador = pipeline.named_steps["clf"]
    if not hasattr(estimador, "feature_importances_"):
        print(f"[{nombre_modelo}] No expone feature_importances_; se omite gráfica.")
        return

    features = pipeline.named_steps["preprocesador"].get_feature_names_out()
    importancias = pd.Series(estimador.feature_importances_, index=features).sort_values()

    plt.figure(figsize=(8, 4.5))
    importancias.plot(kind="barh")
    plt.xlabel("Importancia de las variables")
    plt.ylabel("Características")
    plt.title(f"Importancia de variables - {nombre_modelo}")
    plt.tight_layout()
    plt.show()


def evaluar_modelos_ensamble(
    ruta_csv: str | Path,
    columna_objetivo: str = "Drug",
    columnas_categoricas: list[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 1,
    mostrar_graficas: bool = True,
    directorio_artifacts: str | Path | None = None,  # <-- agregar esto
) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Entrena, compara y guarda modelos de ensamble y métricas en artifacts."""
    if directorio_artifacts is None:
        directorio_artifacts = Path(__file__).resolve().parent / "reports"
    else:
        directorio_artifacts = Path(directorio_artifacts)

    directorio_artifacts.mkdir(parents=True, exist_ok=True)
    
    df = pd.read_csv(ruta_csv)
    X = df.drop(columns=[columna_objetivo])
    y = df[columna_objetivo]

    if columnas_categoricas is None:
        columnas_categoricas = X.select_dtypes(include=["object", "category"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    preprocesador = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), columnas_categoricas),
        ],
        remainder="passthrough",
    )

    modelos = {
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=random_state),
        "AdaBoost_Arboles": AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=random_state),
        "AdaBoost_SVC": AdaBoostClassifier(
            n_estimators=50,
            estimator=SVC(probability=True, kernel="linear", random_state=random_state),
            learning_rate=1.0,
            random_state=random_state,
        ),
    }

    pipelines_entrenados: dict[str, Pipeline] = {}
    resumen = []

    for nombre, clf in modelos.items():
        pipe = Pipeline(steps=[("preprocesador", preprocesador), ("clf", clf)])
        pipe.fit(X_train, y_train)
        pipelines_entrenados[nombre] = pipe

        y_train_pred = pipe.predict(X_train)
        y_test_pred = pipe.predict(X_test)

        acc_train = accuracy_score(y_train, y_train_pred)
        acc_test = accuracy_score(y_test, y_test_pred)
        f1_weighted = f1_score(y_test, y_test_pred, average="weighted")
        f1_macro = f1_score(y_test, y_test_pred, average="macro")

        resumen.append(
            {
                "modelo": nombre,
                "acc_train": round(acc_train, 4),
                "acc_test": round(acc_test, 4),
                "f1_weighted": round(f1_weighted, 4),
                "f1_macro": round(f1_macro, 4),
            }
        )

        print(f"\n=== {nombre} ===")
        print(classification_report(y_test, y_test_pred, zero_division=0))

        if mostrar_graficas:
            _graficar_importancia(pipe, nombre)

    tabla_comparativa = pd.DataFrame(resumen).sort_values(by="f1_macro", ascending=False)

    with open(directorio_artifacts / "resultado_prediccion.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=4, ensure_ascii=False)
    with open(directorio_artifacts / "pipelines_entrenados.json", "w", encoding="utf-8") as f:
            json.dump(pipelines_entrenados, f, indent=4, ensure_ascii=False)
    return pipelines_entrenados, tabla_comparativa


if __name__ == "__main__":
    modelos_entrenados, comparativa = evaluar_modelos_ensamble(
        ruta_csv=Path(__file__).resolve().parent / "data" / "recursos_humanos.csv",
        columna_objetivo="Drug",
        columnas_categoricas=["Sex", "BP", "Cholesterol"],
    )
    print("\nResumen comparativo:")
    print(comparativa.to_string(index=False))

