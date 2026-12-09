"""Builds the Portuguese question set. Gold answers are computed by the
reference pandas code below (written and checked by the author), so every
label is reproducible. Sources: municipios-brasileiros (IBGE codes, kelvins on
GitHub) and covid19br (W. Cota, state-level time series)."""
import json, os
import numpy as np, pandas as pd
from scipy import stats

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")
mu = pd.read_csv(os.path.join(D, "municipios_brasil.csv"))
cv = pd.read_csv(os.path.join(D, "covid_estados.csv"))
st = cv[cv.state != "TOTAL"]           # trap: file also has national TOTAL rows
last = st.sort_values("date").groupby("state").tail(1)
cv["date"] = pd.to_datetime(cv["date"])
Q = []


def add(level, file, question, constraints, fmt, answers):
    Q.append({"id": 1000 + len(Q), "level": level, "file_name": file, "question": question,
              "constraints": constraints, "format": fmt, "gold": [[k, str(v)] for k, v in answers]})


M, C = "municipios_brasil.csv", "covid_estados.csv"
add("easy", M, "Quantos municípios existem no estado de Minas Gerais (uf = MG)?", "Conte as linhas com uf igual a MG.",
    "@n_municipios[valor] onde valor é um inteiro.", [("n_municipios", (mu.uf == "MG").sum())])
add("easy", M, "Qual região do Brasil tem mais municípios?", "Use a coluna regiao.",
    "@regiao[nome] com o nome exatamente como aparece nos dados.", [("regiao", mu.regiao.value_counts().idxmax())])
add("easy", M, "Quantas capitais existem na tabela?", "A coluna capital vale 1 para capitais.",
    "@n_capitais[valor] onde valor é um inteiro.", [("n_capitais", int(mu.capital.sum()))])
add("easy", M, "Qual é a latitude média dos municípios da região Sul?", "Média simples da coluna latitude, arredondada a duas casas decimais.",
    "@latitude_media[valor] com duas casas decimais.", [("latitude_media", f"{mu[mu.regiao=='Sul'].latitude.mean():.2f}")])
add("easy", M, "Qual é o município mais ao norte do Brasil (maior latitude)?", "Use a coluna latitude.",
    "@municipio[nome] com o nome exatamente como nos dados.", [("municipio", mu.loc[mu.latitude.idxmax(), "nome"])])
add("medium", M, "Qual DDD é compartilhado pelo maior número de municípios, e quantos municípios o usam?", "Use a coluna ddd.",
    "@ddd[valor] @n_municipios[valor], ambos inteiros.", [("ddd", mu.ddd.value_counts().idxmax()), ("n_municipios", mu.ddd.value_counts().max())])
add("medium", M, "Quantos fusos horários diferentes aparecem na tabela, e qual estado tem mais municípios fora do fuso America/Sao_Paulo?", "Use as colunas fuso_horario e uf.",
    "@n_fusos[valor] @uf[sigla].", [("n_fusos", mu.fuso_horario.nunique()), ("uf", mu[mu.fuso_horario != "America/Sao_Paulo"].uf.value_counts().idxmax())])
add("medium", M, "Qual é o desvio padrão da longitude dos municípios do Nordeste?", "Desvio padrão amostral (ddof=1), arredondado a três casas decimais.",
    "@desvio_longitude[valor] com três casas decimais.", [("desvio_longitude", f"{mu[mu.regiao=='Nordeste'].longitude.std():.3f}")])
add("medium", M, "Qual estado tem o maior número médio de municípios por DDD?", "Para cada uf, divida o número de municípios pelo número de DDDs distintos.",
    "@uf[sigla] @media[valor] com a média arredondada a uma casa decimal.",
    [("uf", (mu.groupby("uf").size() / mu.groupby("uf").ddd.nunique()).idxmax()), ("media", f"{(mu.groupby('uf').size() / mu.groupby('uf').ddd.nunique()).max():.1f}")])
c = mu[mu.capital == 1]
add("medium", M, "Qual é a correlação de Pearson entre latitude e longitude das capitais?", "Use apenas linhas com capital = 1; arredonde a duas casas decimais.",
    "@correlacao[valor] com duas casas decimais.", [("correlacao", f"{c.latitude.corr(c.longitude):.2f}")])
# distance from Brasília
b = mu[(mu.nome == "Brasília")].iloc[0]
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, [la1, lo1, la2, lo2])
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))
dc = hav(b.latitude, b.longitude, c.latitude, c.longitude)
add("hard", M, "Qual capital estadual fica mais longe de Brasília em linha reta, e a quantos km?", "Use a fórmula de haversine com raio da Terra de 6371 km; considere só capitais (capital = 1). Arredonde a distância para inteiro.",
    "@capital[nome] @distancia_km[valor].", [("capital", c.loc[dc.idxmax(), "nome"]), ("distancia_km", int(round(dc.max())))])
cnt = mu.groupby("uf").size()
add("hard", M, "Quantos estados têm mais municípios do que a média de municípios por estado?", "Calcule o número de municípios por uf, a média entre os estados, e conte quantos estados ficam acima dela.",
    "@n_estados[valor] onde valor é um inteiro.", [("n_estados", int((cnt > cnt.mean()).sum()))])
# covid
add("easy", C, "Qual foi o total de mortes por COVID acumulado no estado de São Paulo (SP) na última data da tabela?", "Use a coluna deaths na linha mais recente de SP.",
    "@mortes[valor] inteiro.", [("mortes", int(last.set_index("state").loc["SP", "deaths"]))])
add("easy", C, "Qual é a última data presente na tabela?", "Use a coluna date.", "@data[AAAA-MM-DD].", [("data", cv.date.max().strftime("%Y-%m-%d"))])
add("medium", C, "Qual estado teve a maior taxa de mortes por 100 mil habitantes na última data?", "Ignore as linhas cujo state é TOTAL. Use deaths_per_100k_inhabitants.",
    "@uf[sigla] @taxa[valor] com a taxa arredondada a duas casas decimais.",
    [("uf", last.loc[last.deaths_per_100k_inhabitants.idxmax(), "state"]), ("taxa", f"{last.deaths_per_100k_inhabitants.max():.2f}")])
s = cv[cv.state == "TOTAL"].copy(); s["mes"] = s.date.dt.to_period("M")
mm = s.groupby("mes").newDeaths.sum()
add("medium", C, "Em qual mês o Brasil registrou mais mortes novas por COVID, e quantas?", "Use as linhas state = TOTAL e some newDeaths por mês.",
    "@mes[AAAA-MM] @mortes[valor] inteiro.", [("mes", str(mm.idxmax())), ("mortes", int(mm.max()))])
add("medium", C, "Qual a letalidade (mortes divididas por casos) do Brasil na última data, em porcentagem?", "Use a linha state = TOTAL da última data: deaths / totalCases * 100, arredondado a duas casas decimais.",
    "@letalidade[valor] com duas casas decimais.", [("letalidade", f"{(lambda r: r.deaths / r.totalCases * 100)(cv[cv.state=='TOTAL'].sort_values('date').iloc[-1]):.2f}")])
r, p = stats.pearsonr(last.vaccinated_per_100_inhabitants, last.deaths_per_100k_inhabitants)
add("hard", C, "Entre os estados, na última data, qual a correlação de Pearson entre vacinados por 100 habitantes e mortes por 100 mil habitantes, e ela é significativa a 5%?", "Ignore state = TOTAL; uma linha por estado na data mais recente. Arredonde r a duas casas.",
    "@correlacao[valor] @significativa[sim ou nao].", [("correlacao", f"{r:.2f}"), ("significativa", "sim" if p < 0.05 else "nao")])
sp = cv[cv.state == "SP"].set_index("date").newCases.rolling(7).mean()
add("hard", C, "Qual foi o pico da média móvel de 7 dias de casos novos em SP e em que data ocorreu?", "Média móvel simples de 7 dias da coluna newCases, só linhas de SP, em ordem de data. Arredonde para inteiro.",
    "@pico[valor] @data[AAAA-MM-DD].", [("pico", int(round(sp.max()))), ("data", sp.idxmax().strftime("%Y-%m-%d"))])
y21 = st[st.date.str.startswith("2021")].groupby("state").newDeaths.sum()
add("hard", C, "Qual estado teve mais mortes novas em 2021 e qual a participação dele no total de mortes de 2021 entre os estados, em porcentagem?", "Ignore state = TOTAL; some newDeaths das datas de 2021. Arredonde a porcentagem a uma casa decimal.",
    "@uf[sigla] @participacao[valor].", [("uf", y21.idxmax()), ("participacao", f"{y21.max() / y21.sum() * 100:.1f}")])

with open(os.path.join(os.path.dirname(D), "questions.jsonl"), "w", encoding="utf-8") as f:
    for q in Q:
        f.write(json.dumps(q, ensure_ascii=False, default=str) + "\n")
print(len(Q), "questions")
for q in Q: print(q["id"], q["level"], q["gold"])
