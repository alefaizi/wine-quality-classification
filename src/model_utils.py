"""Funções auxiliares para avaliação de modelos de classificação."""

import pandas as pd
from sklearn.model_selection import cross_validate


def avaliar_modelo(modelo, X, y, cv, metricas):
    """Executa a validação cruzada e retorna a média de cada métrica.

    Parâmetros:
        modelo: estimador ou Pipeline do scikit-learn.
        X: variáveis explicativas.
        y: variável alvo.
        cv: estratégia de validação cruzada (ex.: StratifiedKFold).
        metricas: lista com os nomes das métricas a calcular.

    Retorna:
        pd.Series com a média de cada métrica entre as rodadas.
    """
    resultado = cross_validate(modelo, X, y, cv=cv, scoring=metricas)
    return pd.DataFrame(resultado).mean().round(3)