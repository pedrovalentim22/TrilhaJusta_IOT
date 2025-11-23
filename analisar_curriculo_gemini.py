import os
import sys
import json
import requests
import textwrap

try:
    import easyocr
except ImportError as e:
        raise RuntimeError(
            "A biblioteca 'easyocr' não está instalada.\n"
            "Instale com:\n"
            "  pip install easyocr opencv-python-headless pillow\n"
        ) from e

try:
    import oracledb
except ImportError as e:
    raise RuntimeError(
        "A biblioteca 'oracledb' não está instalada.\n"
        "Instale com:\n"
        "  pip install oracledb\n"
    ) from e


# Configuração da API do Gemini
GEMINI_MODEL_NAME = "models/gemini-2.5-flash"
GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1/{GEMINI_MODEL_NAME}:generateContent"


def obter_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "A variável de ambiente GEMINI_API_KEY não está definida.\n"
            "Defina assim no PowerShell (exemplo):\n\n"
            '$env:GEMINI_API_KEY = "SUA_CHAVE_AQUI"\n'
        )
    return api_key


def chamar_gemini(prompt: str) -> str:
    """
    Envia o prompt para o Gemini 2.5 Flash via REST e retorna o texto gerado.
    """
    api_key = obter_api_key()

    params = {"key": api_key}
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": prompt
                    }
                ]
            }
        ]
    }

    resp = requests.post(GEMINI_API_URL, params=params, json=payload, timeout=60)

    if resp.status_code != 200:
        try:
            data = resp.json()
            msg = data.get("error", {}).get("message", "")
        except Exception:
            msg = resp.text

        raise RuntimeError(
            f"Erro na chamada ao Gemini (HTTP {resp.status_code}).\n"
            f"Mensagem da API: {msg}"
        )

    data = resp.json()

    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("Resposta do Gemini não contém 'candidates'.")

    parts = candidates[0].get("content", {}).get("parts", [])
    if not parts:
        raise RuntimeError("Resposta do Gemini não contém 'parts' no primeiro candidato.")

    texto_gerado = parts[0].get("text", "")
    if not texto_gerado:
        raise RuntimeError("Resposta do Gemini não contém 'text' no primeiro part.")

    return texto_gerado



# Função para limpar/extrair JSON puro
def extrair_json_puro(resposta: str) -> str:
    """
    Remove blocos Markdown (```json ... ```)
    e tenta extrair apenas o JSON puro entre o primeiro '{' e o último '}'.
    """
    if not resposta:
        raise ValueError("Resposta vazia do modelo; não há JSON para extrair.")

    texto = resposta.strip()

    if texto.startswith("```"):
        linhas = texto.splitlines()
        if linhas and linhas[0].strip().startswith("```"):
            linhas = linhas[1:]
        while linhas and linhas[-1].strip().startswith("```"):
            linhas = linhas[:-1]
        texto = "\n".join(linhas).strip()

    inicio = texto.find("{")
    fim = texto.rfind("}")
    if inicio == -1 or fim == -1 or inicio >= fim:
        raise ValueError(
            "Não foi possível localizar um bloco JSON bem formado na resposta do modelo.\n"
            f"Resposta recebida foi:\n{resposta}"
        )

    json_puro = texto[inicio:fim+1].strip()
    return json_puro


# OCR com EasyOCR
# Inicializa o leitor uma vez só (pt + en)
OCR_READER = easyocr.Reader(['pt', 'en'], gpu=False)


def extrair_texto_da_imagem(caminho_imagem: str) -> str:
    """
    Usa EasyOCR para extrair texto de uma imagem de currículo.
    """
    if not os.path.isfile(caminho_imagem):
        raise FileNotFoundError(f"Arquivo de imagem não encontrado: {caminho_imagem}")

    resultados = OCR_READER.readtext(caminho_imagem, detail=1)

    linhas = []
    for bbox, text, conf in resultados:
        if not text:
            continue
        texto_limpo = text.strip()
        if len(texto_limpo) < 2:
            continue
        linhas.append(texto_limpo)

    texto_final = "\n".join(linhas).strip()

    if not texto_final:
        raise RuntimeError(
            "Nenhum texto legível foi encontrado na imagem.\n"
            "Verifique se o currículo está legível, com boa resolução e contraste."
        )

    return texto_final


# Montagem do prompt de análise de currículo (JSON)
def montar_prompt_analise_curriculo_json(texto_curriculo: str) -> str:
    """
    Monta o prompt para o Gemini retornar um JSON estruturado
    com nome, email, endereço, pontos fortes, análise completa
    e cursos recomendados.
    """
    prompt = f"""
Você é um especialista em análise de currículos na área de tecnologia.

Considere o texto abaixo como o CURRÍCULO COMPLETO de um candidato.
Com base nele, extraia e retorne APENAS um JSON VÁLIDO, sem nenhum texto fora do JSON,
seguindo EXATAMENTE esta estrutura:

{{
  "nome": "Nome completo do candidato ou vazio se não conseguir identificar",
  "email": "Email principal do candidato ou vazio se não conseguir identificar",
  "endereco": "Cidade e estado ou alguma forma de localização aproximada, se conseguir identificar. Se não, deixe vazio.",
  "pontos_fortes": [
    "Ponto forte 1 (por exemplo: boa base em lógica de programação)",
    "Ponto forte 2 (por exemplo: experiência com Java e SQL)",
    "Ponto forte 3 (por exemplo: participação em projetos acadêmicos, etc.)"
  ],
  "analise_completa": "Um parágrafo ou mais com um feedback geral sobre o perfil do candidato, pontos positivos e sugestões.",
  "cursos_recomendados": [
    {{
      "nome_curso": "Nome de um curso ou tópico relevante para esse candidato",
      "categoria": "Categoria do curso (ex: Gestão de Projetos, Programação, Cloud, Soft Skills, etc.)",
      "nivel": "Iniciante | Intermediário | Avançado",
      "justificativa": "Breve explicação de por que este curso é indicado para esse candidato."
    }}
  ]
}}

Regras importantes:
- SEMPRE retorne um JSON 100% válido.
- NÃO inclua comentários, explicações, texto fora do JSON ou Markdown.
- Se alguma informação não puder ser identificada, use string vazia ("") ou lista vazia ([]).
- Se não tiver cursos para recomendar, retorne "cursos_recomendados": [].

========================
CURRÍCULO DO CANDIDATO (OCR):
========================

{texto_curriculo}
"""
    return textwrap.dedent(prompt).strip()


# Configuração do Oracle
ORACLE_USER = "rm556652"
ORACLE_PASSWORD = "120206"
ORACLE_DSN = "oracle.fiap.com.br:1521/ORCL"


def salvar_analise_no_oracle(dados: dict) -> None:
    """
    Salva no Oracle os dados extraídos do JSON do Gemini.
    Espera um dict com:
      - nome (str)
      - email (str)
      - endereco (str)
      - pontos_fortes (list[str])
      - analise_completa (str)

    Regras adicionais:
    - Se já existir um registro com o mesmo EMAIL, apenas avisa e NÃO insere novamente.
    - Se o email vier vazio, insere mesmo assim, mas avisa que não foi possível checar duplicidade.
    """
    nome = dados.get("nome", "")
    email = dados.get("email", "")
    endereco = dados.get("endereco", "")
    pontos_fortes = dados.get("pontos_fortes", [])
    analise_completa = dados.get("analise_completa", "")

    if isinstance(pontos_fortes, list):
        pontos_fortes_str = "; ".join(str(p) for p in pontos_fortes)
    else:
        pontos_fortes_str = str(pontos_fortes)

    conn = None
    cur = None
    try:
        conn = oracledb.connect(
            user=ORACLE_USER,
            password=ORACLE_PASSWORD,
            dsn=ORACLE_DSN,
        )
        cur = conn.cursor()

        # 1) Verificação de duplicidade por EMAIL
        if email and email.strip():
            sql_check = """
                SELECT ID_ANALISE, DATA_ANALISE
                  FROM SKILLUP_ANALISES_CURRICULO
                 WHERE EMAIL = :email
                 FETCH FIRST 1 ROW ONLY
            """
            cur.execute(sql_check, {"email": email.strip()})
            row = cur.fetchone()

            if row:
                id_existente, data_analise = row
                print("\n[AVISO] Já existe uma análise salva para este e-mail no Oracle.")
                print(f"ID_ANALISE existente: {id_existente} | DATA_ANALISE: {data_analise}")
                print("Nenhum novo registro foi inserido para evitar duplicidade.")
                return
        else:
            print("\n[AVISO] E-mail não identificado no currículo.")
            print("Não foi possível verificar duplicidade por e-mail. O registro será inserido mesmo assim.")

        sql_insert = """
            INSERT INTO SKILLUP_ANALISES_CURRICULO
                (NOME, EMAIL, ENDERECO, PONTOS_FORTES, ANALISE_COMPLETA)
            VALUES
                (:nome, :email, :endereco, :pontos_fortes, :analise_completa)
        """

        cur.execute(
            sql_insert,
            {
                "nome": nome,
                "email": email,
                "endereco": endereco,
                "pontos_fortes": pontos_fortes_str,
                "analise_completa": analise_completa,
            },
        )

        conn.commit()
        print("\n[OK] Análise salva com sucesso no Oracle.")

    except Exception as e:
        print("\n[ERRO ORACLE] Falha ao salvar no banco de dados.")
        print(e)
    finally:
        if cur is not None:
            cur.close()
        if conn is not None:
            conn.close()


# Fluxo principal
def main():
    """
    Fluxo:
    - Lê o caminho da imagem dos argumentos (ou usa um padrão).
    - Faz OCR da imagem.
    - Envia o texto pro Gemini pedindo JSON estruturado.
    - Imprime resultado no terminal (incluindo cursos recomendados).
    - Salva nome, email, endereço e pontos fortes no Oracle (com verificação de duplicidade).
    """
    try:
        if len(sys.argv) > 1:
            caminho_imagem = sys.argv[1]
        else:
            caminho_imagem = os.path.join("images", "Imagem1.png")

        print(f"Usando imagem: {caminho_imagem}")

        print("\n[1/4] Fazendo OCR da imagem...")
        texto_curriculo = extrair_texto_da_imagem(caminho_imagem)
        print("\n=== TEXTO EXTRAÍDO (OCR) ===")
        print(texto_curriculo)
        print("=== FIM DO TEXTO EXTRAÍDO ===\n")

        print("[2/4] Montando prompt e enviando para o Gemini...")
        prompt = montar_prompt_analise_curriculo_json(texto_curriculo)
        resposta_bruta = chamar_gemini(prompt)

        print("\n[3/4] Interpretando JSON retornado pelo Gemini...\n")
        resposta_json = extrair_json_puro(resposta_bruta)

        dados = json.loads(resposta_json)

        print("=== DADOS ESTRUTURADOS (JSON) ===")
        print(json.dumps(dados, indent=2, ensure_ascii=False))
        print("=== FIM DOS DADOS ESTRUTURADOS ===\n")

        nome = dados.get("nome", "")
        email = dados.get("email", "")
        endereco = dados.get("endereco", "")
        pontos_fortes = dados.get("pontos_fortes", [])
        analise_completa = dados.get("analise_completa", "")
        cursos_recomendados = dados.get("cursos_recomendados", [])

        if isinstance(pontos_fortes, str):
            pontos_fortes = [pontos_fortes]

        print("=== RESUMO DO CANDIDATO ===")
        print(f"Nome:     {nome or '(não identificado)'}")
        print(f"E-mail:   {email or '(não identificado)'}")
        print(f"Endereço: {endereco or '(não identificado)'}")
        print("\nPontos fortes identificados:")
        if pontos_fortes:
            for i, pf in enumerate(pontos_fortes, start=1):
                print(f"  {i}. {pf}")
        else:
            print("  (nenhum ponto forte identificado)")

        print("\nAnálise completa do perfil:")
        print(analise_completa or "(análise vazia)")

        print("\nCursos de aprimoramento recomendados:")
        if isinstance(cursos_recomendados, list) and cursos_recomendados:
            for i, curso in enumerate(cursos_recomendados, start=1):
                nome_curso = curso.get("nome_curso", "Curso sem nome")
                categoria = curso.get("categoria", "Categoria não informada")
                nivel = curso.get("nivel", "Nível não informado")
                justificativa = curso.get("justificativa", "Sem justificativa.")

                print(f"\n  {i}) {nome_curso}")
                print(f"     Categoria: {categoria}")
                print(f"     Nível:     {nivel}")
                print(f"     Motivo:    {justificativa}")
        else:
            print("  (nenhum curso recomendado retornado pelo modelo)")

        print("\n[4/4] Salvando no Oracle...")
        salvar_analise_no_oracle(dados)

        print("\n=== FLUXO CONCLUÍDO ===")

    except json.JSONDecodeError as e:
        print("\n[ERRO] A resposta do Gemini não pôde ser interpretada como JSON.")
        print("\nResposta bruta foi:\n")
        try:
            print(resposta_bruta)
        except NameError:
            print("(resposta_bruta não definida)")
        print("\nResposta após limpeza tentativa:\n")
        try:
            print(resposta_json)
        except NameError:
            print("(resposta_json não definida)")
        print("\nDetalhes do erro:", e)

    except Exception as e:
        print("\n[ERRO GERAL]")
        print(e)
        print("\nSe quiser, copia essa mensagem inteira e me manda aqui pra eu te ajudar a ajustar.")


if __name__ == "__main__":
    main()
