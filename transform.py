import pandas as pd
import re
# --------------------------------- 1. FUNÇÕES ---------------------------------#

# 1.1 AMOSTRAGEM 
def amostragem(df, notas_desejadas, n_each=2, ids_retirados=None):
    if ids_retirados:
        df = df[~df['id'].isin(ids_retirados)]
    df_filter = df[df['nota_total'].isin(notas_desejadas)]
    df_shuffled = df_filter.sample(frac=1)
    # df_unique_paragraphs = df_shuffled.drop_duplicates(subset=['nota_total', 'num_paragrafos'])
    print(df_shuffled['nota_total'].value_counts())

    df_final = df_shuffled.groupby('nota_total').head(n_each).sample(frac=1.0)
    print(df_final['nota_total'].value_counts())
    return df_final

# 1.2 EXTRAIR ULTIMO PARÁGRAFO 
def extrair_ultimo_paragrafo(texto):
    paragrafos = texto.split('\n')
    return paragrafos[-1].strip() if len(paragrafos) > 0 else ""

# 1.3 EXTRAIR FEATURES GLOBAIS E ESTÁTICAS
def extrair_metricas_texto(texto):
    if not isinstance(texto, str) or not texto.strip():
        return pd.Series([0, 0, 0, 0])

    # 1. Contagens básicas
    palavras = texto.split()
    paragrafos = [p for p in texto.split('\n') if p.strip()]
    sentencas = re.split(r'[.!?]+', texto)
    sentencas = [s for s in sentencas if s.strip()]

    num_palavras = len(palavras)
    num_paragrafos = len(paragrafos)
    
    # 2. Métricas de Complexidade (Proxies)
    # Frases muito longas sugerem períodos compostos (ou falta de pontuação)
    media_palavras_frase = num_palavras / len(sentencas) if sentencas else 0
    # Relação palavras únicas / total (riqueza de vocabulário)
    diversidade_lexical = len(set(palavras)) / num_palavras if num_palavras > 0 else 0
    media_palavras_paragrafo = num_palavras / num_paragrafos if num_paragrafos > 0 else 0

    return pd.Series([round(media_palavras_frase, 2), round(diversidade_lexical, 2), round(media_palavras_paragrafo, 2)])
 
# --------------------------------- 2. PROCESSAMENTO ---------------------------------#
file = r'bases\dataset_redacoes_completo.csv'
df = pd.read_csv(file, usecols=["id", "titulo", "texto_completo", "nota_total", "num_palavras", "num_paragrafos"])
# df.set_index('id', inplace=True)

# 2.1 OBTEM ULTIMO PARÁGRAFO DE CADA REDAÇÃO
df['ultimo_paragrafo'] = df['texto_completo'].apply(extrair_ultimo_paragrafo)

# 2.2 FILTRO DE NOTAS
notas_desejadas = [1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0,10.0, 0.0, 5.0]

# 2.3 EXTRAI FEATURES
df[['media_palavras_frase', 'diversidade_lexical', 'media_palavras_paragrafo']] = df['texto_completo'].apply(extrair_metricas_texto)


def cria_amostragens(treino=True, fs=False, retira_ids=False):
    # few-shot
    if fs:
        df_final_fs = amostragem(df, notas_desejadas, n_each=1)
        colunas_finais_fs = ['id','titulo','texto_completo', 'num_paragrafos', 'num_palavras', 'nota_total', 'ultimo_paragrafo', 'media_palavras_frase', 'diversidade_lexical', 'media_palavras_paragrafo']
        df_final_fs[colunas_finais_fs].reset_index(drop=True).reset_index(drop=True).to_csv(r'bases\dataset_redacoes_few_shot2.csv', index=False)


    # treinar modelo
    if treino:
        if retira_ids:
            if fs:
                ids_fs = df_final_fs['id'].tolist()
            else:
                fs_dataset = pd.read_csv('bases\dataset_redacoes_few_shot.csv')
                ids_fs = fs_dataset['id'].unique().tolist()
            processados1 = pd.read_csv('bases\\resultado_final_consolidado.csv')
            processados2 = pd.read_csv('bases\\resultado_final_consolidado2.csv')
            processados = pd.concat([processados1, processados2])
            ids_ja_processados = processados['id_original'].unique().tolist()
            ids = ids_fs + ids_ja_processados
        else:
            ids = None
        df_final = amostragem(df, notas_desejadas, n_each=10, ids_retirados=ids)
        colunas_finais = ['id','titulo','texto_completo', 'num_paragrafos', 'num_palavras', 'nota_total', 'ultimo_paragrafo', 'media_palavras_frase', 'diversidade_lexical']
        df_final[colunas_finais].reset_index(drop=True).reset_index(drop=True).to_csv(r'bases\dataset_redacoes_tratado3.csv', index=False)

cria_amostragens(treino=True, fs=False, retira_ids=True)