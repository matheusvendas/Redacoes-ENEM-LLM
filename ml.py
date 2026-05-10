import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle
import os

# ============================================================================
# 1. CARREGAMENTO E EXPLORAÇÃO DE DADOS
# ============================================================================

print("=" * 70)
print("PIPELINE DE MACHINE LEARNING - PREDIÇÃO COMPETÊNCIA 5")
print("=" * 70)

# Limpa arquivos antigos para evitar conflito de features
model_path = "modelo_competencia5.pkl"
scaler_path = "scaler_competencia5.pkl"

if os.path.exists(model_path):
    os.remove(model_path)
    print(f"✓ Arquivo antigo removido: {model_path}")
if os.path.exists(scaler_path):
    os.remove(scaler_path)
    print(f"✓ Arquivo antigo removido: {scaler_path}")

# Carrega o dataset
df_ml1 = pd.read_csv("bases/resultado_final_consolidado.csv")
df_ml2 = pd.read_csv("bases/resultado_final_consolidado2.csv")
df_ml3 = pd.read_csv("bases/resultado_final_consolidado3.csv")
df_ml = pd.concat([df_ml1, df_ml2, df_ml3])
df_original1 = pd.read_csv('bases/dataset_redacoes_tratado.csv')
df_original2 = pd.read_csv('bases/dataset_redacoes_tratado2.csv')
df_original3 = pd.read_csv('bases/dataset_redacoes_tratado3.csv')
df_original = pd.concat([df_original1, df_original2, df_original3])
df_ml = df_ml[df_ml['modelo_utilizado'] == 'openai/gpt-oss-120b']
print(len(df_ml))

# Renomeia 'id' de df_original para evitar conflito
df_original = df_original.rename(columns={'id': 'id_dataset'})

df_ml = df_ml.merge(df_original, left_on='id_original', right_on='id_dataset', how='inner')
print(len(df_ml))


print("\n1. EXPLORAÇÃO INICIAL DOS DADOS")
print(f"   - Shape do dataset: {df_ml.shape}")
print(f"   - Colunas disponíveis: {df_ml.columns.tolist()}")
print(f"\n   Primeiras linhas:")
print(df_ml.head())
print(df_ml.columns)

# Define as features (competência 5 + métricas globais)
features_comp5 = ['possui_agente', 'possui_acao', 'possui_meio', 'possui_efeito', 'possui_detalhamento']
features_linguisticas = ['media_palavras_frase', 'diversidade_lexical']
features_extra = ['num_paragrafos', 'num_palavras']  
total_features = features_comp5  + features_linguisticas + features_extra
target = 'nota_total'  # Alternar para a coluna correta se necessário

# Verifica se as colunas existem
print(f"\n   Verificando features...")
for feat in features_comp5:
    if feat in df_ml.columns:
        print(f"   ✓ {feat} encontrada")
    else:
        print(f"   ✗ {feat} NÃO encontrada")

# Se as features exatas não existem, ajusta
if not all(col in df_ml.columns for col in features_comp5):
    print("\n   ⚠ Features exatas não encontradas. Usando colunas numéricas disponíveis:")
    features_comp5 = df_ml.select_dtypes(include=[np.number]).columns.tolist()
    features_comp5 = [col for col in features_comp5 if col != target]
    print(f"   Features ajustadas: {features_comp5}")

# ============================================================================
# 2. PRÉ-PROCESSAMENTO
# ============================================================================

print("\n2. PRÉ-PROCESSAMENTO")

# Remove linhas com valores faltantes nas features ou target
df_clean = df_ml[total_features + [target]].dropna()
print(f"   - Dados após remover NaN: {df_clean.shape}")
print(f"   - Dados removidos: {df_ml.shape[0] - df_clean.shape[0]}")

# Separa features e target
X = df_clean[total_features]
y = df_clean[target]

print(f"\n   Estatísticas da variável alvo (nota):")
print(f"   - Mín: {y.min():.2f}")
print(f"   - Máx: {y.max():.2f}")
print(f"   - Média: {y.mean():.2f}")
print(f"   - Desvio Padrão: {y.std():.2f}")

print(f"\n   Estatísticas das features:")
print(X.describe().round(2))

# ============================================================================
# 3. DIVISÃO TREINO-TESTE
# ============================================================================

print("\n3. DIVISÃO TREINO-TESTE")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42
)

print(f"   - Treino: {X_train.shape[0]} amostras")
print(f"   - Teste: {X_test.shape[0]} amostras")

# Normalização dos dados
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"   - Dados normalizados (StandardScaler)")

# ============================================================================
# 4. TREINAMENTO DE MÚLTIPLOS MODELOS
# ============================================================================

print("\n4. TREINAMENTO DE MODELOS")
print("-" * 70)

models = {
    'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Random Forest': RandomForestRegressor(
        n_estimators=100, 
        max_depth=15, 
        random_state=42,
        n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingRegressor(
        n_estimators=100, 
        max_depth=5, 
        learning_rate=0.1,
        random_state=42
    )
}

results = {}

for model_name, model in models.items():
    print(f"\n   Treinando: {model_name}")
    
    # Treina o modelo
    model.fit(X_train_scaled, y_train)
    
    # Predições
    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)
    
    # Métricas
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    mae = mean_absolute_error(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    
    # Validação cruzada
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
    
    results[model_name] = {
        'model': model,
        'r2_train': r2_train,
        'r2_test': r2_test,
        'mae': mae,
        'rmse': rmse,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }
    
    print(f"   ├─ R² Treino: {r2_train:.4f}")
    print(f"   ├─ R² Teste: {r2_test:.4f}")
    print(f"   ├─ MAE: {mae:.4f}")
    print(f"   ├─ RMSE: {rmse:.4f}")
    print(f"   └─ CV (5-fold): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# ============================================================================
# 5. SELEÇÃO DO MELHOR MODELO
# ============================================================================

print("\n5. SELEÇÃO DO MELHOR MODELO")
print("-" * 70)

best_model_name = max(results.keys(), key=lambda x: results[x]['r2_test'])
best_model = results[best_model_name]['model']

print(f"\n   ✓ Melhor modelo: {best_model_name}")
print(f"     - R² Teste: {results[best_model_name]['r2_test']:.4f}")
print(f"     - RMSE: {results[best_model_name]['rmse']:.4f}")
print(f"     - MAE: {results[best_model_name]['mae']:.4f}")

# ============================================================================
# 6. OTIMIZAÇÃO DE HIPERPARÂMETROS (OPCIONAL)
# ============================================================================

if best_model_name == 'Gradient Boosting':
    print("\n6. OTIMIZAÇÃO DE HIPERPARÂMETROS (Gradient Boosting)")
    print("-" * 70)
    
    param_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2]
    }
    
    grid_search = GridSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        verbose=0
    )
    
    grid_search.fit(X_train_scaled, y_train)
    best_params = grid_search.best_params_
    
    print(f"\n   Melhores parâmetros: {best_params}")
    print(f"   Melhor score (CV): {grid_search.best_score_:.4f}")
    
    best_model = grid_search.best_estimator_

# ============================================================================
# 7. IMPORTÂNCIA DAS FEATURES
# ============================================================================

print("\n7. IMPORTÂNCIA DAS FEATURES")
print("-" * 70)

if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': total_features,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n   Ranking de importância:")
    for idx, row in feature_importance.iterrows():
        print(f"   {idx + 1}. {row['feature']}: {row['importance']:.4f}")

# ============================================================================
# 8. AVALIAÇÃO FINAL
# ============================================================================

print("\n8. AVALIAÇÃO FINAL NO CONJUNTO DE TESTE")
print("-" * 70)

y_pred_final = best_model.predict(X_test_scaled)

r2_final = r2_score(y_test, y_pred_final)
mae_final = mean_absolute_error(y_test, y_pred_final)
rmse_final = np.sqrt(mean_squared_error(y_test, y_pred_final))

print(f"\n   R² Score: {r2_final:.4f}")
print(f"   MAE (Erro Médio Absoluto): {mae_final:.4f}")
print(f"   RMSE (Raiz do Erro Quadrático Médio): {rmse_final:.4f}")
print(f"\n   Interpretação:")
print(f"   - O modelo explica {r2_final*100:.2f}% da variância nas notas")
print(f"   - Erro médio de ±{mae_final:.2f} pontos na escala 0-200")

# ============================================================================
# 9. SALVAR O MODELO
# ============================================================================

print("\n9. SALVANDO O MODELO")
print("-" * 70)

with open(model_path, 'wb') as f:
    pickle.dump(best_model, f)

with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)

print(f"\n   ✓ Modelo salvo em: {model_path}")
print(f"   ✓ Scaler salvo em: {scaler_path}")

# ============================================================================
# 10. DEMONSTRAÇÃO DE PREDIÇÃO
# ============================================================================

print("\n10. DEMONSTRAÇÃO DE PREDIÇÕES")
print("-" * 70)

# Predições em algumas amostras do teste
print(f"\n   Primeiras 5 predições:")
for i in range(min(5, len(X_test))):
    real = y_test.iloc[i]
    pred = y_pred_final[i]
    erro = abs(real - pred)
    print(f"   Amostra {i+1}: Real={real:.2f}, Predito={pred:.2f}, Erro={erro:.2f}")

# ============================================================================
# 11. FUNÇÃO PARA FAZER PREDIÇÕES
# ============================================================================

def predict_competencia5(agente, meio, acao, detalhamento, efeito, media_palavras_frase, diversidade_lexical, num_paragrafos=0, num_palavras=0):
    """
    Faz uma predição para a competência 5.
    
    Args:
        agente: valor da feature agente
        meio: valor da feature meio
        acao: valor da feature acao
        detalhamento: valor da feature detalhamento
        efeito: valor da feature efeito
        num_paragrafos: número de parágrafos (opcional)
        num_palavras: número de palavras (opcional)
    
    Returns:
        Nota predita (proxy para nota final)
    """
    with open(scaler_path, 'rb') as f:
        scaler_loaded = pickle.load(f)
    
    with open(model_path, 'rb') as f:
        model_loaded = pickle.load(f)
    
    # Cria array com as 7 features
    features_array = np.array([[agente, acao, meio, efeito, detalhamento, media_palavras_frase, diversidade_lexical, num_paragrafos, num_palavras]])
    
    # Normaliza
    features_scaled = scaler_loaded.transform(features_array)
    
    # Prediz
    prediction = model_loaded.predict(features_scaled)[0]
    
    return prediction

# Exemplo de uso da função
print("\n11. EXEMPLO DE USO DA FUNÇÃO DE PREDIÇÃO")
print("-" * 70)

# Tira valores do teste para exemplo
amostra_exemplo = X_test.iloc[35]
nota_real = y_test.iloc[35]

print(amostra_exemplo)

pred_exemplo = predict_competencia5(
    agente=amostra_exemplo.iloc[0],
    acao=amostra_exemplo.iloc[1],
    meio=amostra_exemplo.iloc[2],
    efeito=amostra_exemplo.iloc[3],
    detalhamento=amostra_exemplo.iloc[4],
    media_palavras_frase=amostra_exemplo.iloc[5],
    diversidade_lexical=amostra_exemplo.iloc[6],
    num_paragrafos=amostra_exemplo.iloc[7],
    num_palavras=amostra_exemplo.iloc[8]
)

print(f"\n   Nota Real: {nota_real:.2f}")
print(f"   Nota Predita: {pred_exemplo:.2f}")
print(f"   Erro: {abs(nota_real - pred_exemplo):.2f} pontos")

print("\n" + "=" * 70)
print("✓ PIPELINE CONCLUÍDO COM SUCESSO!")
print("=" * 70)