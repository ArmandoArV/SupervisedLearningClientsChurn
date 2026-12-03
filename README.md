# SupervisedLearningClientsChurn

Proyecto del curso **EPG4001 — Aprendizaje Supervisado** (Magíster en
Inteligencia Artificial, Pontificia Universidad Católica de Chile).

Predicción de **fuga de clientes** (*customer churn*) mediante clasificación
supervisada, aplicando el flujo completo del curso: EDA → preprocesamiento →
modelamiento → evaluación con validación cruzada y métricas → manejo de clases
desbalanceadas.

**Pregunta de investigación principal:** ¿qué variables sociodemográficas,
contractuales y de servicios contratados están más asociadas a la fuga de
clientes en una empresa de telecomunicaciones, y qué modelo de clasificación
supervisada logra el mejor desempeño predictivo una vez abordado el
desbalance de clases?

## Contenido

- **`main.ipynb`** — Notebook principal con el análisis completo (con outputs).
- **`build_notebook.py`** — Script que genera `main.ipynb` celda por celda.
- **`requirements.txt`** — Dependencias de Python.

## Dataset

Se trabaja con un **único** dataset, descargado automáticamente con
[`kagglehub`](https://github.com/Kaggle/kagglehub) (cacheado localmente tras
la primera ejecución):

| Dataset | Kaggle ID | Filas | Rol |
|---------|-----------|-------|-----|
| Telco Customer Churn (IBM) | `yeanzc/telco-customer-churn-ibm-dataset` | 7 043 | Único — features demográficas, contractuales, de servicios, CLTV y motivo de fuga |

## Modelos y técnicas

- **Clasificadores:** Regresión Logística, LDA, QDA, Naive Bayes, *k*-NN,
  Árbol de Decisión, Random Forest, SVM (RBF).
- **Evaluación:** *accuracy*, *precision*, *recall*, F1, matriz de confusión,
  curva ROC / AUC, validación cruzada estratificada (5-fold).
- **Desbalance:** `class_weight`, undersampling, oversampling, SMOTE y
  selección de la **probabilidad de corte óptima**.

## Uso

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# registrar el kernel para el notebook
python -m ipykernel install --user --name churn-venv \
  --display-name "Python (SupervisedLearningClientsChurn)"

# opción A: regenerar y ejecutar el notebook desde el script
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=churn-venv main.ipynb

# opción B: abrir de forma interactiva
jupyter lab main.ipynb
```
