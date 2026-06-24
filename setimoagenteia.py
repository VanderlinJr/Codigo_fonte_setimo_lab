# Autor: Vanderlin Jr.

import fitz
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Manipulação de datas e horários do sistema.
from datetime import datetime
##############################################################################
# CONFIGURAÇÃO
##############################################################################

PDF_ESTATUTO = r"C:\guiaagenteia\estatuto_geral.pdf"

PDF_REGIMENTO = r"C:\guiaagenteia\Resolução_198__0654522__Regimento_Geral.pdf"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

TOP_K = 2

##############################################################################
# LLM LOCAL
##############################################################################

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0.01,
    num_ctx=4096
)

##############################################################################
# EMBEDDINGS
##############################################################################

print("Carregando embeddings...")

embedding_model = SentenceTransformer(
    "intfloat/multilingual-e5-base"
)

print("Embeddings carregados.")

##############################################################################
# FUNÇÕES AUXILIARES
##############################################################################

def ler_pdf(pdf_path):

    texto = ""

    pdf = fitz.open(pdf_path)

    for pagina in pdf:

        texto += pagina.get_text()

    pdf.close()

    return texto


def gerar_embedding(texto):

    return embedding_model.encode(
        texto,
        normalize_embeddings=True
    ).astype(np.float32)

##############################################################################
# LEITURA DOS PDFs
##############################################################################

print("Lendo Estatuto...")

estatuto_texto = ler_pdf(PDF_ESTATUTO)

print("Lendo Regimento...")

regimento_texto = ler_pdf(PDF_REGIMENTO)

##############################################################################
# CRIAÇÃO DOS ÍNDICES
##############################################################################

def criar_indice(texto, fonte):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    partes = splitter.split_text(texto)

    chunks = []

    for parte in partes:

        chunks.append({
            "texto": parte,
            "fonte": fonte
        })

    print(f"{fonte}: {len(chunks)} chunks")

    embeddings = np.array(
        [gerar_embedding(chunk["texto"]) for chunk in chunks],
        dtype=np.float32
    )

    dimensao = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimensao)

    index.add(embeddings)

    return index, chunks

##############################################################################
# INDEXAÇÃO
##############################################################################

print("Indexando Estatuto...")

index_estatuto, chunks_estatuto = criar_indice(
    estatuto_texto,
    "Estatuto Geral"
)

print("Indexando Regimento...")

index_regimento, chunks_regimento = criar_indice(
    regimento_texto,
    "Regimento Geral"
)

##############################################################################
# BUSCA VETORIAL
##############################################################################

def recuperar_documentos(
        pergunta,
        index,
        chunks,
        k=TOP_K
):

    pergunta_emb = np.array(
        [gerar_embedding(pergunta)],
        dtype=np.float32
    )

    scores, indices = index.search(
        pergunta_emb,
        k
    )

    resultados = []

    for pos, idx in enumerate(indices[0]):

        resultados.append({
            "texto": chunks[idx]["texto"],
            "fonte": chunks[idx]["fonte"],
            "score": float(scores[0][pos])
        })

    return resultados

##############################################################################
# FERRAMENTAS
##############################################################################

def consultar_estatuto(pergunta):

    return recuperar_documentos(
        pergunta,
        index_estatuto,
        chunks_estatuto
    )


def consultar_regimento(pergunta):

    return recuperar_documentos(
        pergunta,
        index_regimento,
        chunks_regimento
    )


def consultar_ambos(pergunta):

    docs_estatuto = consultar_estatuto(pergunta)

    docs_regimento = consultar_regimento(pergunta)

    return docs_estatuto + docs_regimento

##############################################################################
# AGENTE
##############################################################################

def agente_unifesp(pergunta):

    pergunta_lower = pergunta.lower()

    ##########################################################################
    # DECISÃO
    ##########################################################################

    if "estatuto" in pergunta_lower:

        rota = "ESTATUTO"

        docs = consultar_estatuto(pergunta)

    elif "regimento" in pergunta_lower:

        rota = "REGIMENTO"

        docs = consultar_regimento(pergunta)

    else:

        rota = "AMBOS"

        docs = consultar_ambos(pergunta)

    print(f"\n[ROTA ESCOLHIDA PELO AGENTE: {rota}]")

    ##########################################################################
    # MONTA CONTEXTO
    ##########################################################################

    contexto = ""

    for doc in docs:

        contexto += f"""

[FONTE: {doc['fonte']}]

{doc['texto']}

========================================================

"""

    ##########################################################################
    # PROMPT
    ##########################################################################

    prompt = f"""
Você é um Especialista em Estatuto e Regimento da Universidade Federal de São Paulo (UNIFESP).
ROTA UTILIZADA:
{rota}
REGRAS:
1. Utilize apenas o contexto fornecido.
2. Nunca invente informações.
3. Nunca utilize conhecimento externo.
4. Se a resposta não estiver presente no contexto, responda:
"Não encontrei essa informação no Estatuto ou Regimento Geral da UNIFESP."
5. Sempre informe a fonte.
6. Cite claramente o documento utilizado.
CONTEXTO:
{contexto}
PERGUNTA:
{pergunta}
FORMATO:
Resposta:
Fundamentação:
Fonte:
"""
    resposta = llm.invoke(prompt)
    return resposta.content

##############################################################################
# TESTES
##############################################################################

print("\n")
print("=" * 70)
print("AGENTE ESPECIALISTA EM ESTATUTO E REGIMENTO DA UNIFESP")
print("=" * 70)

pergunta = "Qual é a função da Reitoria?"
#pergunta = "Segundo o Estatuto, qual é a finalidade da Unifesp?"
#pergunta = "Segundo o Regimento Geral, quais são as atribuições da Reitoria?"
#pergunta = "Quais são os órgãos colegiados da Unifesp?"
#pergunta = "Quais são os Conselhos Centrais?"


resposta = agente_unifesp(pergunta)

print("\n")
print("=" * 70)
print("RESPOSTA")
print("=" * 70)
print(resposta)

##############################################################################
# SALVAR RESPOSTA EM ARQUIVO .TXT
##############################################################################

datahora = datetime.now().strftime("%Y%m%d_%H%M%S")

arquivo_saida = (
    f"c:/guiaagenteia/"
    f"resposta_agente_estatuto_regimento_{datahora}.txt"
)

with open(arquivo_saida, "w", encoding="utf-8") as f:
    f.write("AGENTE ESPECIALISTA EM ESTATUTO E REGIMENTO DA UNIFESP\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Data/Hora: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n\n")
    f.write(f"Pergunta:\n{pergunta}\n\n")
    f.write("Resposta:\n")
    f.write(resposta)

print(f"\nResposta salva em:\n{arquivo_saida}")