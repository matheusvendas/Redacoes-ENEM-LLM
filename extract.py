import uol_redacoes_xml
import pandas as pd

essays = uol_redacoes_xml.load()
# print(len(essays))
# # ~2000
# print(essays[0].text)
# # texto original da primeira redação
print([attr for attr in essays[0].__dir__() if not attr.startswith('_')])
# exibe os atributos do objeto de redação (exceto os privados, que começam com '_')

def build_structured_dataset(essays):
    data = []
    for i, e in enumerate(essays):
        # Garantimos que scores seja um dicionário, mesmo que venha vazio
        scores_dict = getattr(e, 'scores', {}) 
        if not isinstance(scores_dict, dict):
            scores_dict = {}

        data.append({
            "id": i+1,
            "titulo": e.title,
            "texto_completo": e.text,
            "comentarios_professor": " ".join(e.comments) if hasattr(e, 'comments') else "",
            "nota_total": e.final_score,
            "c1": scores_dict.get('1', 0), 
            "c2": scores_dict.get('2', 0),
            "c3": scores_dict.get('3', 0),
            "c4": scores_dict.get('4', 0),
            "c5": scores_dict.get('5', 0),
            "num_palavras": len(e.text.split()),
            "num_paragrafos": len(e.text.split('\n'))
        })
    return pd.DataFrame(data)

df_ml = build_structured_dataset(essays)
print(df_ml.head())
# print(df_ml.columns)
# print(len(df_ml))
# df_ml.to_csv("dataset_redacoes_completo.csv", index=False)
# print(f"Dataset estruturado criado com {len(df_ml)} linhas.")