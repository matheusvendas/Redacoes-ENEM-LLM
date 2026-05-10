from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
import os
import time
from prompt import system_prompt, texto, data, ids, models
import pandas as pd
load_dotenv()

client = os.getenv("GROQ_API_KEY")
cliente_ds = os.getenv("DEEPSEEK_API_KEY")

df = pd.read_csv(r"bases\dataset_redacoes_tratado3.csv")
try:
    processados1 = pd.read_csv(r"bases\resultado_final_consolidado.csv")
    processados2 = pd.read_csv(r"bases\resultado_final_consolidado2.csv")
    processados = pd.concat([processados1, processados2])
    ids_processados = processados['id_original'].unique().tolist()
except FileNotFoundError:
    ids_processados = []

ids_few_shot = [1206, 1283, 1835, 1656, 1561, 1035, 502, 1841, 2018, 1744, 2027]

ids_para_pular = set(ids_processados + ids_few_shot)

df_para_processar = df[~df['id'].isin(ids_para_pular)].copy()

print(f"Total no original: {len(df)}")
print(f"Já processados/Few-shot: {len(ids_para_pular)}")
print(f"Restantes para a nova leva: {len(df_para_processar)}")


parser = JsonOutputParser()
prompt_template = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("user", "Avalie a redação {indice} - {titulo}: {redacao}")
]).partial(
    texto=texto, 
    data=data
)

if not os.path.exists("bases"):
    os.makedirs("bases")

resultados = []
models_chains = {}

# Inicializa as chains para cada modelo
for model_name in models:
    if model_name != "deepseek-chat":
        chain = prompt_template | ChatGroq(
            model=model_name, 
            api_key=client,
            temperature=0,
            max_retries=3,
            model_kwargs={"response_format": {"type": "json_object"}}
        ) | parser
    else:
        chain = prompt_template | ChatDeepSeek(
            model=model_name, 
            api_key=cliente_ds,
            temperature=0,
            max_retries=3,
            model_kwargs={"response_format": {"type": "json_object"}}
        ) | parser
    models_chains[model_name] = chain

# Processa cada redação com cada modelo
for i in range(len(df_para_processar)):
    redacao = df_para_processar.iloc[i]["ultimo_paragrafo"]
    titulo = df_para_processar.iloc[i]["titulo"]
    id_original = df_para_processar['id'].iloc[i]
    
    for model_name in models:
        try:
            chain = models_chains[model_name]
            print(f"[{model_name}] Processando redação {i+1}/{len(df_para_processar)}...")
            response = chain.invoke({"indice": i + 1, "redacao": redacao, "titulo": titulo})
            
            response['id_original'] = id_original
            response['modelo_utilizado'] = model_name
            resultados.append(response)
            
        except Exception as e:
            print(f"Erro no modelo {model_name} na redação {i+1}: {e}")
            # Continua com o próximo modelo em vez de quebrar
            time.sleep(2)
            continue
    
    # Checkpoint a cada 10 redações
    if (i + 1) % 10 == 0:
        filename = f"bases/checkpoint_progresso.csv"
        pd.DataFrame(resultados).to_csv(filename, index=False)
        print(f"Checkpoint salvo: {filename}\n") 

# Salva o resultado final consolidado
pd.DataFrame(resultados).to_csv("bases/resultado_final_consolidado3.csv", index=False)
print("Sucesso! Extração concluída.")

