# aith-automl
Проект для курса AutoML
Сорева: [Mercedes-Benz Greener Manufacturing](https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/overview)
---

## 1. LightAutoML (Baseline)
Был запущен AutoML в двух конфигурациях:
*   **Config 1 (Fast, 300s):** Линейные модели + LightGBM. Результат: `0.5694`.
*   **Config 2 (Robust, 600s):** Расширенный ансамбль, 5-fold CV, тюнинг гиперпараметров.
*   **Метрика:** **0.5730**

---

## 2. Собственные решения (Manual Pipelines)

Для попытки превзойти бейзлайн были реализованы три стратегии, основанные на разных принципах Feature Engineering и моделирования.

### Попытка №1: Decompostition & Gradient Boosting
*   **Гипотеза:** Снижение размерности через PCA и ICA поможет уменьшить шум от сотен бинарных признаков, а Target Encoding улучшит работу с категориями.
*   **Пайплайн:** `TargetEncoder` $\rightarrow$ `PCA/ICA` $\rightarrow$ `XGBoost`.
*   **Результат:** `0.5503`


### Попытка №2: Stacking & Target Transformation
*   **Гипотеза:**
    1.  Распределение целевой переменной имеет "тяжелый хвост", поэтому применено логарифмирование `np.log1p(y)`.
    2.  Для разреженных данных (sparse) эффективны линейные модели с регуляризацией (ElasticNet), а для нелинейных зависимостей — бустинг. Их объединение (Stacking) должно помочь.
*   **Пайплайн:**
    *   *Base Models:* `ElasticNet` (с RobustScaler) + `XGBoost`.
    *   *Meta Model:* `Lasso`.
*   **Результат:** **0.5700**


### Попытка №3: Unsupervised Features & Bagging
*   **Гипотеза:** Кластеризация данных (K-Means) позволит выявить скрытые группы в данных, что станет сильной фичей для рандом фореста.
*   **Пайплайн:** `OrdinalEncoder` $\rightarrow$ `K-Means Features` $\rightarrow$ `Random Forest`.
*   **Результат:** `0.5498`

## Kaggle sumbission:
### Была выбрана модель со второй попытки, тк она показала наилучшие результаты. На приват скоре видим, что метрика отличается лишь в третьем знаке после запятой
![photo_2025-12-12_19-34-03.jpg](photo_2025-12-12_19-34-03.jpg)