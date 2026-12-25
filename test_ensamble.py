import json
from pathlib import Path

import pandas as pd

# Ajusta el nombre del archivo si tu script no se llama "modelo_ensamble.py"
from ensamble import evaluar_modelos_ensamble


def test_ensamble(tmp_path: Path):
    # 1. Crear un CSV sintético pequeño pero balanceado (para que stratify=y funcione)
    datos = pd.DataFrame(
        {
            "Age": [23, 47, 28, 61, 35, 52, 41, 29, 55, 38, 44, 31],
            "Sex": ["F", "M", "F", "F", "M", "M", "F", "M", "F", "M", "F", "M"],
            "BP": ["HIGH", "LOW", "NORMAL", "LOW", "HIGH", "NORMAL", "HIGH", "LOW", "NORMAL", "HIGH", "LOW", "NORMAL"],
            "Cholesterol": ["HIGH", "HIGH", "NORMAL", "HIGH", "NORMAL", "HIGH", "HIGH", "NORMAL", "HIGH", "NORMAL", "HIGH", "NORMAL"],
            "Na_to_K": [25.3, 13.1, 7.8, 18.0, 22.1, 9.5, 24.0, 11.2, 8.9, 19.5, 12.4, 10.1],
            "Drug": ["drugY", "drugC", "drugX", "drugY", "drugY", "drugX", "drugY", "drugC", "drugX", "drugY", "drugC", "drugX"],
        }
    )
    csv_prueba = tmp_path / "drugs_test.csv"
    datos.to_csv(csv_prueba, index=False)

    carpeta_artifacts = tmp_path / "artifacts"

    # 2. Ejecutar la función bajo prueba sin mostrar ventanas de matplotlib
    pipelines, comparativa = evaluar_modelos_ensamble(
        ruta_csv=csv_prueba,
        columna_objetivo="Drug",
        columnas_categoricas=["Sex", "BP", "Cholesterol"],
        test_size=0.25,
        random_state=1,
        mostrar_graficas=False,
        directorio_artifacts=carpeta_artifacts,
    )

    # 3. Comprobaciones básicas sobre los modelos devueltos
    modelos_esperados = {"RandomForest", "GradientBoosting", "AdaBoost_Arboles", "AdaBoost_SVC"}
    assert set(pipelines.keys()) == modelos_esperados
    assert len(comparativa) == len(modelos_esperados)
    assert set(["modelo", "acc_train", "acc_test", "f1_weighted", "f1_macro"]).issubset(comparativa.columns)

    # 4. Comprobar que las métricas estén en rango válido [0, 1]
    assert comparativa["acc_test"].between(0.0, 1.0).all()
    assert comparativa["f1_macro"].between(0.0, 1.0).all()

    # 5. Comprobar que se guardaron los archivos en artifacts
    ruta_json = carpeta_artifacts / "resultado_prediccion.json"
    assert ruta_json.exists()
    with open(ruta_json, encoding="utf-8") as f:
        resumen_json = json.load(f)
    assert len(resumen_json) == len(modelos_esperados)

    for nombre in modelos_esperados:
        assert (carpeta_artifacts / f"{nombre}.joblib").exists()

    # 6. Comprobar que un pipeline guardado puede predecir un registro nuevo
    nuevo_paciente = datos.drop(columns=["Drug"]).iloc[[0]]
    prediccion = pipelines["RandomForest"].predict(nuevo_paciente)
    assert len(prediccion) == 1