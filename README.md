# LoL Esports Data Lakehouse (Serverless)

[![CI](https://github.com/sudanvannin/lol-esports-data/actions/workflows/ci.yml/badge.svg)](https://github.com/sudanvannin/lol-esports-data/actions/workflows/ci.yml)

Nascido da vontade de criar uma alternativa superior, mais rápida e independente ao *gol.gg*, este projeto evoluiu para um pipeline de dados **100% gratuito e automatizado** de partidas competitivas de League of Legends.

Ele abandona as arquiteturas de dados tradicionais pesadas (como clusters sempre ligados e Bancos SQL pagos) em favor de uma stack **Cloud-Native Serverless** inteligente. Usando **GitHub Actions**, **MotherDuck** e **Render**, o sistema consolida as métricas históricas de ouro, torneios e WinRates diariamente a custo zero, com queries retornando em milissegundos.

## Stack Tecnológica

- **Orquestração & ETL:** GitHub Actions 
- **Data Engine:** DuckDB (Pandas / SQL local)
- **Data Lake Cloud:** MotherDuck (Managed DuckDB)
- **Web App:** FastAPI + Jinja HTML (Deploy no Render)
- **Machine Learning:** scikit-learn + XGBoost (modelo de probabilidade pré-partida)
- **Qualidade:** pytest (20+ módulos de teste), Black, Ruff e MyPy no CI

## Destaques

- **Ingestão automatizada** de 3 fontes (LoL Esports API, Match Feed, Oracle's Elixir) via GitHub Actions: diária, semanal e refresh rápido a cada 5 minutos para a web.
- **Lakehouse Bronze → Silver → Gold** com DuckDB, publicado no MotherDuck.
- **Feature store sem vazamento temporal** (Elo, forma recente, head-to-head, continuidade de elenco) com cerca de 7.900 séries de 11 ligas.
- **Modelo pré-partida (XGBoost)** com ROC AUC de 0,71 e Brier score de 0,216 no conjunto de teste temporal. Metodologia em [docs/prematch_training.md](docs/prematch_training.md).
- **Web app** com páginas de jogadores, times, torneios, rankings, comparação e probabilidades de vitória.

---

## Arquitetura 

```text
LoL Esports API ──┐
Match Feed API ───┼──> GitHub Actions Runner ──> Bronze (Local JSON/CSV)
Oracle's Elixir ──┘    (Cron Diário/Semanal)             │
                                                         ▼
                                                Data Processing
                                                  (DuckDB)
                                                         │
                                                         ▼
    Render Web App <────── md:lolesports ──────  Silver (Parquets Locais)
   (FastAPI / HTML)           (Query)                    │
      (Grátis)                                           ▼
                            MotherDuck  <------- script upload_to_motherduck.py
```

## Como funciona?
1. **Cron Jobs**: Todo dia (API) e domingo (Elixir) o GitHub acorda a branch `.github/workflows`, baixa os dados crús e os joga num disco temporário.
2. **Pipelines Python**: Em seguida o Action processa os Parquets limpos localmente usando Pandas/DuckDB e joga na nuvem (MotherDuck) com um comando mágico.
3. **Frontend**: O site não tem banco de dados local. Toda vez que um usuário acessa, a `web/db.py` joga uma query remota (`md:lolesports`) direto no MotherDuck, que por usar um banco embarcado distribuído retorna tabelas ricas em milisegundos usando apenas 40MB da memória do Web Server.

---

## Quick Start 

**Aviso:** O projeto não exige mais instalação do Docker de dezenas de containers localmente.

### 1. Preparar o GitHub (ETL Database)
1. Crie uma conta gratuita em [MotherDuck.com](https://app.motherduck.com/) e gere seu Token.
2. No seu repositório no GitHub, vá em **Settings > Secrets and variables > Actions** e adicione as variáveis:
   - `MOTHERDUCK_TOKEN`
   - `LOL_ESPORTS_API_KEY` (Sua chave da Riot Games)
3. Na aba *Actions*, as schedules `ingestion_daily.yml` e `oracles_weekly.yml` cuidarão da ingestão.

### 2. Preparar e Ligar a Web App
Recomendado usar o [Render.com](https://render.com/) (Free Tier).

1. Crie um Web Service no Render apontando para este repositório (`main`).
2. Adicione nas **Environment Variables** do Render o seu `MOTHERDUCK_TOKEN`.
3. O Render encontrará automaticamente o `Dockerfile` raíz e as portas corretas. Feito!

---

## Desenvolvimento Local (Testando o UI)

Quer só rodar o site do seu VS Code local para ver as tabelas e gráficos da Riot?

```bash
# 1. Defina o token do Motherduck no seu terminal (Linux/Mac)
export MOTHERDUCK_TOKEN="seu_token_aqui"

# (PowerShell no Windows)
$env:MOTHERDUCK_TOKEN="seu_token_aqui"

# 2. Instale os requerimentos Web apenas
pip install -r requirements.txt

# 3. Suba o site
uvicorn web.app:app --host 127.0.0.1 --port 8000
``` 
Acesse `http://localhost:8000`. Não é preciso ter os Parquets pesados armazenados no seu SSD! O DuckDB pegará tudo da Cloud.

---

## Estrutura principal
```
lol-esports-data/
├── .github/workflows/    # Pipelines ETL (GitHub Actions substituindo o Airflow)
├── src/                  # Ferramentas originais de ingestão em Python
├── scripts/              # Transformações (Bronze -> Silver) e script do MotherDuck
├── web/                  # Web App FastAPI completa e páginas HTML (Jinja2)
├── tests/                # Testes automatizados (pytest)
├── docs/                 # Plano de validação Gold e treino do modelo
├── Dockerfile            # Configuração level de Hosting (Render)
└── requirements.txt      # Dependências puras
```
