"""Genera main.ipynb: Proyecto de Aprendizaje Supervisado (Churn de clientes).

Este script arma el notebook celda por celda con nbformat. Es un artefacto de
construcción: el entregable es main.ipynb (con outputs ejecutados).

Dataset único: IBM Telco Customer Churn (Kaggle: yeanzc/telco-customer-churn-ibm-dataset).
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ---------------------------------------------------------------------------
md(r"""
# EPG4001 Aprendizaje Supervisado
## Proyecto — Predicción de *Churn* de Clientes en Telecomunicaciones (IBM Telco Dataset)
**Profesor:** Dr. Jorge Luis Bazán
**Curso:** EPG4001 — Aprendizaje Supervisado
**Institución:** Pontificia Universidad Católica de Chile — Magíster en Inteligencia Artificial

**Integrantes:** _(completar)_

---

## 1. Introducción y contextualización del problema

La **fuga de clientes** (*customer churn*) es uno de los problemas de negocio
más estudiados con aprendizaje supervisado: retener un cliente existente es
sustancialmente más económico que adquirir uno nuevo, por lo que anticipar qué
clientes están en riesgo de fuga permite a la empresa actuar preventivamente
(ofertas de retención, mejoras de servicio, contacto proactivo). La literatura
en minería de datos aplicada a telecomunicaciones (Ahmad et al., 2019; Lalwani
et al., 2022) muestra que modelos de clasificación supervisada —desde
regresión logística hasta ensambles de árboles— logran identificar con buena
precisión a los clientes en riesgo a partir de variables demográficas,
contractuales y de uso de servicios, y que el **desbalance de clases**
(la mayoría de los clientes no se fuga) es el principal desafío metodológico.

### 1.1 Pregunta de investigación principal

> **¿Qué variables sociodemográficas, contractuales y de servicios contratados
> están más asociadas a la fuga de clientes en una empresa de
> telecomunicaciones, y qué modelo de clasificación supervisada logra el mejor
> desempeño predictivo una vez abordado el desbalance de clases?**

### 1.2 Preguntas secundarias

1. ¿Cómo se relacionan el tipo de contrato, los servicios contratados y la
   antigüedad del cliente con la probabilidad de fuga?
2. ¿Mejora la detección de clientes en riesgo el uso de técnicas de manejo de
   clases desbalanceadas (`class_weight`, *undersampling*, *oversampling*,
   SMOTE) y el ajuste de la probabilidad de corte, respecto de un modelo base?
3. ¿Cuáles son las variables más relevantes para explicar la fuga según los
   modelos ajustados, y qué recomendaciones de negocio se derivan de ello?

### 1.3 Objetivos

1. Explorar y describir el conjunto de datos, tratando valores faltantes y
   variables no aptas para el modelamiento (fuga de información).
2. Construir nuevas variables a partir de la combinación de variables
   categóricas y numéricas existentes, y definir un plan de análisis.
3. Ajustar y comparar los clasificadores supervisados vistos en el curso
   (Regresión Logística, LDA, QDA, Naive Bayes, *k*-NN, Árbol de Decisión,
   Random Forest, SVM) mediante validación cruzada y métricas de desempeño.
4. Aplicar y comparar técnicas de manejo de clases desbalanceadas y
   selección de la probabilidad de corte óptima.
5. Interpretar los resultados y responder a las preguntas de investigación
   con foco en su aplicabilidad para el negocio.

## 2. Fuente de datos

Se utiliza un **único conjunto de datos**: *Telco Customer Churn (IBM
dataset)*, publicado en Kaggle por IBM Cognos Analytics
(`yeanzc/telco-customer-churn-ibm-dataset`). Corresponde a **7 043 clientes**
de una empresa de telecomunicaciones en California (EE.UU.), con variables
demográficas, de servicios contratados, de facturación y una variable
objetivo `Churn Value` (1 = el cliente se fugó, 0 = se mantiene activo). A
diferencia de la versión más difundida de este dataset (`blastchar/telco-
customer-churn`), esta versión IBM añade variables de negocio como el
**CLTV** (*Customer Lifetime Value*), un **Churn Score** propietario y el
**motivo de fuga** (`Churn Reason`), lo que permite un análisis más rico —
aunque, como se discute en la sección 3, algunas de estas variables deben
excluirse del modelamiento por constituir fuga de información (*data
leakage*).
""")

# ---------------------------------------------------------------------------
md(r"""
## 0. Configuración del entorno

Importamos las librerías utilizadas y fijamos una **semilla** (`RANDOM_STATE`)
en todos los procesos aleatorios (partición train/test, validación cruzada,
remuestreo) para que los resultados sean reproducibles.
""")

code(r"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
try:
    from IPython.display import display
except ImportError:
    display = print

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, cross_val_predict)

from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
    classification_report, precision_recall_curve)
from sklearn.inspection import permutation_importance

from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams["figure.figsize"] = (8, 5)
pd.set_option("display.max_columns", 50)
print("Entorno listo. scikit-learn + imbalanced-learn cargados.")
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. Carga de datos con `kagglehub`

Descargamos el dataset **IBM Telco Customer Churn** desde Kaggle. `kagglehub`
cachea el archivo localmente, por lo que ejecuciones posteriores no vuelven a
descargarlo.
""")

code(r"""
import kagglehub, os

telco_path = kagglehub.dataset_download("yeanzc/telco-customer-churn-ibm-dataset")
excel_file = [f for f in os.listdir(telco_path) if f.endswith(".xlsx")][0]
df_raw = pd.read_excel(os.path.join(telco_path, excel_file))

print("IBM Telco Customer Churn ->", df_raw.shape)
df_raw.head()
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. Descripción de los datos y preprocesamiento

### 2.1 Descripción general

El dataset contiene **33 columnas**: identificadores, variables geográficas
(todas las filas corresponden a clientes de California, EE.UU.), variables
demográficas (`Gender`, `Senior Citizen`, `Partner`, `Dependents`), variables
de servicios contratados (telefonía, internet, seguridad, respaldo,
protección de dispositivo, soporte técnico, streaming), variables
contractuales y de facturación (`Contract`, `Paperless Billing`, `Payment
Method`, `Monthly Charges`, `Total Charges`), y variables de resultado
(`Churn Label`, `Churn Value`, `Churn Score`, `CLTV`, `Churn Reason`).

La **variable objetivo** del análisis es `Churn Value` (1 = fuga, 0 = cliente
activo).
""")

code(r"""
print("Dimensiones:", df_raw.shape)
df_raw.info()
""")

code(r"""
print("Valores faltantes por columna:")
display(df_raw.isna().sum()[df_raw.isna().sum() > 0])

print("\nBalance de la variable objetivo (Churn Value):")
print(df_raw["Churn Value"].value_counts(normalize=True).round(3).to_dict())
""")

md(r"""
### 2.2 Variables excluidas del modelamiento (fuga de información y ruido)

Antes de modelar es indispensable identificar variables que **no deben
usarse como predictoras**:

- **`CustomerID`**: identificador sin valor predictivo.
- **`Count`, `Country`, `State`**: son **constantes** (1, "United States",
  "California" para las 7 043 filas), no aportan información.
- **`City`, `Zip Code`, `Lat Long`, `Latitude`, `Longitude`**: variables
  geográficas de altísima cardinalidad (1 129 ciudades distintas) que
  añadirían ruido y dimensionalidad sin una justificación de negocio clara
  en este análisis; se documentan pero no se incluyen como predictoras.
- **`Churn Label`**: es la misma variable objetivo codificada como texto
  ("Yes"/"No") — usarla sería trivial (fuga de información directa).
- **`Churn Score`**: es un *score* propietario de IBM que ya predice el
  riesgo de fuga (correlación de 0.66 con `Churn Value`, ver celda
  siguiente). Incluirlo sería **hacer trampa**: estaríamos usando la salida
  de otro modelo de churn como insumo del nuestro.
- **`Churn Reason`**: solo está informado para clientes que **ya se
  fugaron** (nulo para el resto) — es información posterior al evento que
  se quiere predecir. Se usa únicamente de forma **descriptiva** en la
  sección de EDA (§3.5), nunca como predictora.

`CLTV` (*Customer Lifetime Value*) sí se mantiene como predictora: su
correlación con `Churn Value` es baja (-0.13), por lo que es razonable
tratarla como una covariable de negocio legítima y no como una fuga directa.
""")

code(r"""
print("Correlación Churn Score vs Churn Value:",
      round(df_raw["Churn Score"].corr(df_raw["Churn Value"]), 3), "-> se excluye (fuga de información)")
print("Correlación CLTV vs Churn Value:",
      round(df_raw["CLTV"].corr(df_raw["Churn Value"]), 3), "-> se conserva como predictora")
""")

md(r"""
### 2.3 Limpieza

- `Total Charges` viene como texto y tiene 11 valores en blanco, todos
  correspondientes a clientes con `Tenure Months == 0` (clientes nuevos que
  aún no han recibido una primera facturación). Se convierte a numérico y se
  imputa en 0 para esos casos (consistente con "aún no ha pagado nada").
- Se eliminan las columnas descritas en 2.2.
""")

code(r"""
df = df_raw.copy()

df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
mask_new = df["Total Charges"].isna()
print("Clientes nuevos con Total Charges en blanco:", mask_new.sum(),
      "| Tenure Months de esos casos:", df.loc[mask_new, "Tenure Months"].unique())
df.loc[mask_new, "Total Charges"] = 0.0

drop_cols = [
    "CustomerID", "Count", "Country", "State", "City", "Zip Code",
    "Lat Long", "Latitude", "Longitude",
    "Churn Label", "Churn Score", "Churn Reason",
]
df = df.drop(columns=drop_cols)
df = df.rename(columns={"Churn Value": "Churn"})

print("Dimensiones tras limpieza:", df.shape)
display(df.head())
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. Análisis exploratorio y visualización

### 3.1 Distribución de la variable objetivo
""")

code(r"""
ax = sns.countplot(x="Churn", data=df)
ax.set_title("Distribución de la variable objetivo (Churn)")
ax.set_xticklabels(["No fuga (0)", "Fuga (1)"])
for p in ax.patches:
    ax.annotate(f"{p.get_height():,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.show()
print(df["Churn"].value_counts(normalize=True).round(3).to_dict())
""")

md(r"""
El dataset está **moderadamente desbalanceado** (~26.5% de fuga), lo que se
retoma en la sección 7 al comparar estrategias de manejo del desbalance.

### 3.2 Variables numéricas por clase
""")

code(r"""
num_cols = ["Tenure Months", "Monthly Charges", "Total Charges", "CLTV"]
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, col in zip(axes.ravel(), num_cols):
    sns.kdeplot(data=df, x=col, hue="Churn", fill=True, common_norm=False, ax=ax)
    ax.set_title(col)
fig.suptitle("Densidad de variables numéricas por clase (0 = no fuga, 1 = fuga)", y=1.02)
plt.tight_layout(); plt.show()
""")

code(r"""
plt.figure(figsize=(6, 5))
corr = df[num_cols + ["Churn"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Matriz de correlación — variables numéricas")
plt.show()
""")

md(r"""
### 3.3 Tasa de fuga por variables categóricas contractuales y de servicios
""")

code(r"""
cat_cols_eda = ["Contract", "Internet Service", "Payment Method", "Paperless Billing"]
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, col in zip(axes.ravel(), cat_cols_eda):
    (df.groupby(col)["Churn"].mean().sort_values()
       .plot(kind="bar", ax=ax, color=sns.color_palette("deep")[0]))
    ax.set_title(f"Tasa de fuga por {col}"); ax.set_ylabel("P(Churn=1)")
    ax.tick_params(axis="x", rotation=25)
plt.tight_layout(); plt.show()
""")

md(r"""
### 3.4 Tasa de fuga por variables demográficas
""")

code(r"""
cat_cols_demo = ["Gender", "Senior Citizen", "Partner", "Dependents"]
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, col in zip(axes, cat_cols_demo):
    (df.groupby(col)["Churn"].mean().sort_values()
       .plot(kind="bar", ax=ax, color=sns.color_palette("deep")[1]))
    ax.set_title(f"Tasa de fuga por {col}"); ax.set_ylabel("P(Churn=1)")
plt.tight_layout(); plt.show()
""")

md(r"""
### 3.5 Análisis descriptivo del motivo de fuga (`Churn Reason`)

Aunque no se usa como predictora (§2.2), el motivo declarado de fuga es
valioso para **interpretar** los resultados del modelo y para las
recomendaciones de negocio (§8-9).
""")

code(r"""
top_reasons = df_raw.loc[df_raw["Churn Value"] == 1, "Churn Reason"].value_counts().nlargest(10)
top_reasons.sort_values().plot(kind="barh", figsize=(8, 5), color=sns.color_palette("deep")[3])
plt.title("Top 10 motivos declarados de fuga")
plt.xlabel("Nº de clientes")
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. Definición de variables y plan de análisis

### 4.1 Nuevas variables

Siguiendo el criterio de explorar combinaciones de variables categóricas y
numéricas antes de modelar, se construyen:

- **`Num Additional Services`** *(combinación de categóricas → numérica)*:
  cuenta cuántos de los 7 servicios opcionales (líneas múltiples, seguridad
  online, respaldo online, protección de dispositivo, soporte técnico,
  streaming TV, streaming películas) tiene contratados el cliente.
- **`Avg Monthly Spend`** *(combinación de numéricas)*: `Total Charges /
  max(Tenure Months, 1)`, el gasto mensual promedio histórico, que puede
  diferir del `Monthly Charges` actual si el cliente cambió de plan.
- **`Tenure Group`** *(numérica → categórica, *binning*)*: agrupa la
  antigüedad en tramos de negocio (`0-1 año`, `1-2 años`, `2-4 años`,
  `4-6 años`, `+6 años`).
- **`Contract_Internet`** *(combinación de categóricas → nueva categoría)*:
  cruza `Contract` con `Internet Service` para identificar segmentos de
  riesgo (p. ej. "Month-to-month + Fiber optic").

### 4.2 Plan de análisis

1. Partición estratificada train/test (75/25) sobre los datos ya limpios y
   con las nuevas variables.
2. *Pipeline* de preprocesamiento (imputación + escalamiento numérico,
   codificación *one-hot* de categóricas) dentro de un `ColumnTransformer`,
   para evitar fuga de información entre *folds*.
3. Ajuste de los clasificadores del curso con validación cruzada
   estratificada (5-fold, métrica F1) y evaluación sobre el test.
4. Comparación de estrategias de manejo del desbalance de clases sobre los
   dos modelos de referencia (Regresión Logística y Random Forest).
5. Selección de la probabilidad de corte óptima usando probabilidades
   *out-of-fold* (sin usar el test para la calibración, evitando fuga).
6. Interpretación de variables relevantes (coeficientes, importancia por
   permutación) y respuesta a las preguntas de investigación.
""")

code(r"""
service_cols = ["Multiple Lines", "Online Security", "Online Backup",
                "Device Protection", "Tech Support", "Streaming TV", "Streaming Movies"]

df["Num Additional Services"] = (df[service_cols] == "Yes").sum(axis=1)
df["Avg Monthly Spend"] = df["Total Charges"] / df["Tenure Months"].clip(lower=1)
df["Tenure Group"] = pd.cut(
    df["Tenure Months"], bins=[-1, 12, 24, 48, 72, np.inf],
    labels=["0-1 año", "1-2 años", "2-4 años", "4-6 años", "+6 años"])
df["Contract_Internet"] = df["Contract"] + " + " + df["Internet Service"]

display(df[["Num Additional Services", "Avg Monthly Spend", "Tenure Group",
            "Contract_Internet"]].head())
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

(df.groupby("Num Additional Services")["Churn"].mean()
   .plot(kind="bar", ax=axes[0], color=sns.color_palette("deep")[2]))
axes[0].set_title("Tasa de fuga por Nº de servicios adicionales")
axes[0].set_ylabel("P(Churn=1)")

(df.groupby("Tenure Group", observed=True)["Churn"].mean()
   .plot(kind="bar", ax=axes[1], color=sns.color_palette("deep")[4]))
axes[1].set_title("Tasa de fuga por grupo de antigüedad")
axes[1].tick_params(axis="x", rotation=20)

(df.groupby("Contract_Internet")["Churn"].mean().sort_values(ascending=False).head(8)
   .plot(kind="barh", ax=axes[2], color=sns.color_palette("deep")[5]))
axes[2].set_title("Top 8 segmentos Contrato+Internet con mayor fuga")
axes[2].invert_yaxis()

plt.tight_layout(); plt.show()
""")

md(r"""
**Nota sobre `Num Additional Services`.** La relación con la fuga **no es
monótona**: la tasa de fuga sube de 0 a 2 servicios adicionales (máximo
~37-38%) y luego cae de forma sostenida hasta ~5% en clientes con los 7
servicios. Esto es relevante porque un modelo **lineal** (Regresión
Logística) solo puede capturar una tendencia promedio (positiva o negativa)
en una variable numérica, mientras que modelos no lineales (árboles,
Random Forest) pueden representar esta forma de "U invertida" — una
limitación a tener en cuenta al interpretar coeficientes lineales de esta
variable en la sección 8.
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. Técnicas del curso utilizadas

- **Preprocesamiento**: `SimpleImputer`, `StandardScaler`, `OneHotEncoder`
  dentro de un `ColumnTransformer`/`Pipeline` para evitar fuga de información.
- **Clasificadores supervisados**: Regresión Logística, Análisis
  Discriminante Lineal y Cuadrático (LDA/QDA), Naive Bayes Gaussiano, *k*-NN,
  Árbol de Decisión, Random Forest y SVM (kernel RBF).
- **Validación cruzada estratificada** (5-fold) para estimar el desempeño
  fuera de muestra de forma robusta.
- **Métricas de clasificación**: *accuracy*, *precision*, *recall*, F1,
  matriz de confusión, curva ROC y AUC.
- **Manejo de clases desbalanceadas**: `class_weight`, *undersampling*,
  *oversampling* aleatorio y SMOTE (Chawla et al., 2002), comparados sobre un
  conjunto común de métricas.
- **Selección de probabilidad de corte óptima** mediante la curva
  F1-vs-umbral mediante probabilidades *out-of-fold*.
- **Innovación computacional**: importancia de variables por
  **permutación** (`sklearn.inspection.permutation_importance`), más robusta
  que la importancia por impureza de Random Forest porque no está sesgada
  hacia variables numéricas de alta cardinalidad.
""")

# ---------------------------------------------------------------------------
md(r"""
## 6. Formulación y evaluación de métodos

### 6.1 Partición de datos y preprocesamiento
""")

code(r"""
X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)

numeric_features = X_train.select_dtypes(include="number").columns.tolist()
categorical_features = X_train.select_dtypes(exclude="number").columns.tolist()
print("Numéricas:", numeric_features)
print("Categóricas:", categorical_features)
print("Train:", X_train.shape, "| Test:", X_test.shape)

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features),
])
""")

md(r"""
### 6.2 Clasificadores base

Se entrenan los principales clasificadores supervisados del curso dentro de
un `Pipeline` que encapsula el preprocesamiento. Para cada modelo se reporta
la **validación cruzada** (5-fold, F1) sobre el entrenamiento y las métricas
sobre el **conjunto de test**.
""")

code(r"""
models = {
    "Regresión Logística": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "LDA": LinearDiscriminantAnalysis(),
    "QDA": QuadraticDiscriminantAnalysis(reg_param=0.1),
    "Naive Bayes": GaussianNB(),
    "k-NN": KNeighborsClassifier(n_neighbors=15),
    "Árbol de Decisión": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE),
    "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
}


def evaluate_models(models, preprocessor, X_tr, y_tr, X_te, y_te, cv_folds=5):
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        cv_f1 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1", n_jobs=-1)
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        if hasattr(pipe, "predict_proba"):
            y_score = pipe.predict_proba(X_te)[:, 1]
        else:
            y_score = pipe.decision_function(X_te)
        rows.append({
            "Modelo": name,
            "CV F1 (media)": cv_f1.mean(),
            "CV F1 (sd)": cv_f1.std(),
            "Accuracy": accuracy_score(y_te, y_pred),
            "Precision": precision_score(y_te, y_pred),
            "Recall": recall_score(y_te, y_pred),
            "F1": f1_score(y_te, y_pred),
            "ROC AUC": roc_auc_score(y_te, y_score),
        })
        fitted[name] = pipe
        print(f"OK - {name}")
    results = pd.DataFrame(rows).set_index("Modelo").sort_values("F1", ascending=False)
    return results, fitted


results, fitted = evaluate_models(models, preprocessor, X_train, y_train, X_test, y_test)
""")

md(r"""
### 6.3 Comparación de modelos
""")

code(r"""
display(results.round(4))
""")

code(r"""
ax = results["F1"].sort_values().plot(kind="barh", color=sns.color_palette("deep")[2])
ax.set_title("Comparación de modelos — F1 en test")
ax.set_xlabel("F1-score")
for i, v in enumerate(results["F1"].sort_values()):
    ax.text(v, i, f" {v:.3f}", va="center")
plt.tight_layout(); plt.show()
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 7))
for name, pipe in fitted.items():
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=name)
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_title("Curvas ROC — modelos base")
plt.show()
""")

code(r"""
best_name = results.index[0]
best_pipe = fitted[best_name]
y_pred_best = best_pipe.predict(X_test)
print(f"Mejor modelo base por F1: {best_name}\n")
print(classification_report(y_test, y_pred_best, target_names=["No fuga", "Fuga"]))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred_best),
                       display_labels=["No fuga", "Fuga"]).plot(cmap="Blues")
plt.title(f"Matriz de confusión — {best_name}")
plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 7. Ajuste de modelos alternativos: manejo del desbalance de clases

El dataset tiene ~26.5% de clientes con fuga: un desbalance moderado que
puede llevar a que los modelos privilegien la clase mayoritaria (menor
*recall* de la clase de interés). Se comparan, sobre **Regresión Logística**
(modelo lineal de referencia) y **Random Forest** (modelo no lineal de
referencia):

1. **Base** (sin ajuste).
2. **`class_weight="balanced"`**.
3. **Undersampling** aleatorio de la clase mayoritaria.
4. **Oversampling** aleatorio de la clase minoritaria.
5. **SMOTE** (sobremuestreo sintético, sólo aplicado en el *fold* de
   entrenamiento para evitar fuga de información).
""")

code(r"""
def eval_pipe(pipe, name):
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_score = pipe.predict_proba(X_test)[:, 1]
    return {
        "Estrategia": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC AUC": roc_auc_score(y_test, y_score),
    }

rows = []
for base_name, clf in [("LogReg", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                        ("RandomForest", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE))]:
    rows.append(eval_pipe(Pipeline([("prep", preprocessor), ("m", clf)]), f"{base_name} base"))

for base_name, clf in [("LogReg", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
                        ("RandomForest", RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE))]:
    rows.append(eval_pipe(Pipeline([("prep", preprocessor), ("m", clf)]), f"{base_name} class_weight"))

rows.append(eval_pipe(ImbPipeline([("prep", preprocessor),
    ("under", RandomUnderSampler(random_state=RANDOM_STATE)),
    ("m", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]), "LogReg + Undersampling"))

rows.append(eval_pipe(ImbPipeline([("prep", preprocessor),
    ("over", RandomOverSampler(random_state=RANDOM_STATE)),
    ("m", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]), "LogReg + Oversampling"))

rows.append(eval_pipe(ImbPipeline([("prep", preprocessor),
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("m", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]), "LogReg + SMOTE"))

rows.append(eval_pipe(ImbPipeline([("prep", preprocessor),
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("m", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE))]), "RandomForest + SMOTE"))

imbalance_results = pd.DataFrame(rows).set_index("Estrategia").sort_values("F1", ascending=False)
display(imbalance_results.round(4))
""")

md(r"""
### 7.1 Efecto del desbalance en la matriz de confusión
""")

code(r"""
base_lr = Pipeline([("prep", preprocessor),
    ("m", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]).fit(X_train, y_train)
smote_lr = ImbPipeline([("prep", preprocessor),
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("m", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]).fit(X_train, y_train)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, model, title in [(axes[0], base_lr, "LogReg base"),
                         (axes[1], smote_lr, "LogReg + SMOTE")]:
    ConfusionMatrixDisplay(confusion_matrix(y_test, model.predict(X_test)),
                           display_labels=["No fuga", "Fuga"]).plot(cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(title)
plt.tight_layout(); plt.show()
""")

md(r"""
### 7.2 Selección de la probabilidad de corte óptima

El umbral por defecto (0.5) rara vez es óptimo bajo desbalance. Para elegir un
umbral sin usar el conjunto de test (evitando fuga de información en la
elección del hiperparámetro), se obtienen probabilidades **fuera de muestra**
(*out-of-fold*) sobre el conjunto de entrenamiento mediante `cross_val_predict`,
se busca el umbral que maximiza el F1 sobre esas probabilidades, y **luego**
se evalúa dicho umbral, ya fijo, sobre el conjunto de test.
""")

code(r"""
logit_pipe = Pipeline([("prep", preprocessor),
    ("m", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
oof_proba = cross_val_predict(logit_pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

thresholds = np.linspace(0.05, 0.95, 181)
f1s_oof = [f1_score(y_train, (oof_proba >= t).astype(int)) for t in thresholds]
best_t = thresholds[int(np.argmax(f1s_oof))]

plt.plot(thresholds, f1s_oof)
plt.axvline(best_t, color="red", ls="--", label=f"umbral óptimo (OOF) = {best_t:.2f}")
plt.axvline(0.5, color="gray", ls=":", label="umbral 0.5")
plt.xlabel("Umbral de decisión"); plt.ylabel("F1-score (out-of-fold, train)")
plt.title("F1 vs. umbral de corte — LogReg (probabilidades OOF)")
plt.legend(); plt.show()

logit_pipe.fit(X_train, y_train)
test_proba = logit_pipe.predict_proba(X_test)[:, 1]
print(f"F1 en test con umbral 0.50:        {f1_score(y_test, (test_proba >= 0.5).astype(int)):.4f}")
print(f"F1 en test con umbral óptimo {best_t:.2f}: {f1_score(y_test, (test_proba >= best_t).astype(int)):.4f}")
print(f"Recall en test con umbral óptimo:   {recall_score(y_test, (test_proba >= best_t).astype(int)):.4f}")
""")

# ---------------------------------------------------------------------------
md(r"""
## 8. Interpretación de resultados

### 8.1 Importancia de variables (permutación) — Random Forest
""")

code(r"""
rf_pipe = Pipeline([("prep", preprocessor),
    ("m", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE))]).fit(X_train, y_train)

perm = permutation_importance(rf_pipe, X_test, y_test, n_repeats=10,
                               random_state=RANDOM_STATE, scoring="f1", n_jobs=-1)
perm_importances = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()

perm_importances.tail(12).plot(kind="barh", figsize=(8, 5.5), color=sns.color_palette("deep")[4])
plt.title("Importancia por permutación (top 12) — Random Forest")
plt.xlabel("Caída media de F1 al permutar la variable")
plt.tight_layout(); plt.show()
""")

md(r"""
### 8.2 Coeficientes de la Regresión Logística

La Regresión Logística permite una lectura directa de la dirección del
efecto de cada categoría (positivo = aumenta la probabilidad de fuga).
""")

code(r"""
logit_fitted = logit_pipe  # ya ajustado en la sección 7.2
feat_names = logit_fitted.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(logit_fitted.named_steps["m"].coef_[0], index=feat_names).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
coefs.head(8).plot(kind="barh", ax=axes[0], color=sns.color_palette("deep")[0])
axes[0].set_title("Coeficientes que más reducen la fuga")
coefs.tail(8).plot(kind="barh", ax=axes[1], color=sns.color_palette("deep")[3])
axes[1].set_title("Coeficientes que más aumentan la fuga")
plt.tight_layout(); plt.show()
""")

md(r"""
### 8.3 Relación entre CLTV y fuga

`CLTV` (valor de vida del cliente) permite evaluar el **impacto económico**
de la fuga: ¿la empresa está perdiendo clientes de alto o de bajo valor?
""")

code(r"""
sns.boxplot(x="Churn", y="CLTV", data=df)
plt.xticks([0, 1], ["No fuga", "Fuga"])
plt.title("CLTV según fuga de cliente")
plt.tight_layout(); plt.show()

print(df.groupby("Churn")["CLTV"].median())
""")

# ---------------------------------------------------------------------------
md(r"""
## 9. Conclusiones, limitaciones y referencias

### 9.1 Respuesta a la pregunta de investigación principal

- Entre los ocho clasificadores base (§6.3), **QDA** (F1 ≈ 0.626) y **Naive
  Bayes** (F1 ≈ 0.607) —ambos modelos **generativos** que asumen
  distribuciones Gaussianas por clase— obtienen el mejor F1 en test,
  superando a modelos de mayor varianza como **Random Forest** (F1 ≈ 0.578)
  y **Árbol de Decisión** (F1 ≈ 0.540). Sin embargo, el **ROC AUC** es muy
  similar entre todos los modelos (0.82-0.86): la capacidad de *ranking* de
  los clientes por riesgo es comparable, y buena parte de la diferencia en
  F1 se explica por qué tan bien calza el umbral por defecto (0.5) con cada
  modelo, no por una diferencia real en el poder discriminante — de ahí la
  relevancia de ajustar el umbral (§7.2).
- Las variables más asociadas a la fuga —tanto por importancia de
  permutación en Random Forest como por la magnitud de los coeficientes de
  la Regresión Logística (§8.1-8.2)— son consistentemente el **tipo de
  contrato** (`Month-to-month` eleva fuertemente el riesgo frente a
  contratos de 1-2 años), el **tipo de servicio de internet** (fibra óptica
  muestra mayor fuga que DSL o sin internet), el segmento cruzado
  **`Contract_Internet`**, la **antigüedad** (`Tenure Months`) y tener o no
  **`Dependents`**. El **número de servicios adicionales** también es
  relevante, pero con una relación **no monótona** (§4, nota): el riesgo
  sube hasta 2 servicios adicionales y luego cae sostenidamente, algo que
  Random Forest captura mejor que la Regresión Logística.

### 9.2 Respuesta a las preguntas secundarias

- Las estrategias de manejo del desbalance (§7) **aumentan el *recall*** de
  la clase minoritaria (fuga) de forma marcada: de 0.54 (Regresión Logística
  base) a 0.74-0.82 con `class_weight`, remuestreo o SMOTE, a costa de bajar
  la *precision* de ~0.66 a ~0.52-0.58. El F1 mejora de 0.595 a ~0.636-0.639
  con cualquiera de estas estrategias. Ajustar la **probabilidad de corte**
  (§7.2) usando probabilidades *out-of-fold* —sin remuestrear ni modificar
  el modelo— logra una mejora prácticamente idéntica (F1 = 0.639 con umbral
  0.33), siendo una alternativa más simple y computacionalmente más
  económica que el remuestreo.
- Los motivos de fuga más declarados (§3.5) —precio, ofertas de la
  competencia y atención al cliente/soporte— son coherentes con las
  variables más influyentes del modelo (contrato, tipo de servicio de
  internet, soporte técnico), lo que sugiere dos focos de acción concretos
  para retención: **migrar clientes de contrato mensual a contratos
  anuales** (p. ej. con descuentos) y **reforzar la atención/soporte en
  clientes con fibra óptica**, el segmento con mayor fuga observada.
- El **CLTV** (§8.3) es levemente menor en clientes que se fugan (mediana
  4 238) que en los que se mantienen (mediana 4 620), pero la diferencia es
  moderada (correlación de -0.13) — la empresa no pierde exclusivamente a
  sus clientes de mayor valor, aunque existe una leve tendencia a perder
  clientes algo por debajo de la mediana de valor.

### 9.3 Limitaciones y perspectivas futuras

- El dataset corresponde a una única empresa y a clientes de un solo estado
  (California), por lo que los hallazgos no necesariamente generalizan a
  otras geografías o proveedores.
- Se excluyeron deliberadamente `Churn Score` y `Churn Reason` por fuga de
  información; un trabajo futuro podría comparar el desempeño del modelo
  propio contra el `Churn Score` de IBM como *benchmark* externo.
- Quedan como perspectivas futuras la calibración de probabilidades
  (`CalibratedClassifierCV`), la búsqueda de hiperparámetros vía
  `GridSearchCV`/`RandomizedSearchCV`, y el uso de métodos de explicabilidad
  más finos (SHAP) para complementar la importancia por permutación.

### 9.4 Referencias

- Ahmad, A. K., Jafar, A., & Aljoumaa, K. (2019). Customer churn prediction
  in telecom using machine learning in big data platform. *Journal of Big
  Data*, 6(1), 1-24.
- Lalwani, P., Mishra, M. K., Chadha, J. S., & Sethi, P. (2022). Customer
  churn prediction system: a machine learning approach. *Computing*, 104,
  271-294.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002).
  SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial
  Intelligence Research*, 16, 321-357.
- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An
  Introduction to Statistical Learning* (2nd ed.). Springer.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python.
  *Journal of Machine Learning Research*, 12, 2825-2830.
- Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A
  Python Toolbox to Tackle the Curse of Imbalanced Datasets in Machine
  Learning. *Journal of Machine Learning Research*, 18(17), 1-5.
- IBM Cognos Analytics (n.d.). Telco Customer Churn dataset. Kaggle:
  `yeanzc/telco-customer-churn-ibm-dataset`.

### 9.5 Anexo: librerías utilizadas

| Librería | Uso | Instalación |
|---|---|---|
| `pandas` | manipulación de datos | https://pypi.org/project/pandas/ |
| `numpy` | cómputo numérico | https://pypi.org/project/numpy/ |
| `matplotlib` | visualización | https://pypi.org/project/matplotlib/ |
| `seaborn` | visualización estadística | https://pypi.org/project/seaborn/ |
| `scikit-learn` | modelamiento y métricas | https://pypi.org/project/scikit-learn/ |
| `imbalanced-learn` | manejo de clases desbalanceadas | https://pypi.org/project/imbalanced-learn/ |
| `kagglehub` | descarga del dataset | https://pypi.org/project/kagglehub/ |
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {
    "display_name": "Python (SupervisedLearningClientsChurn)",
    "language": "python",
    "name": "churn-venv",
}
with open("main.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"main.ipynb generado con {len(cells)} celdas.")
