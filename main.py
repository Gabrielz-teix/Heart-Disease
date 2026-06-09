import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, DictionaryLearning
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from xgboost import XGBClassifier
from tabpfn import TabPFNClassifier
from tabpfn_extensions.embedding import TabPFNEmbedding

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

warnings.filterwarnings("ignore")


# ==============================================================
# CONFIGURAÇÃO
# ==============================================================

CAMINHO_CSV    = "./Dataset/Processed_Data/dataset_unificado.csv"
RANDOM_STATE   = 42
N_FOLDS        = 5
TEST_SIZE      = 0.2
SAE_LATENT_DIM = 16
SAE_EPOCHS     = 400
SAE_BATCH_SIZE = 32
SAE_L1_LAMBDA  = 5e-2

# Colunas suspeitas de vazamento de informação
# (resultado de cateterismo/angiografia — diretamente ligadas ao diagnóstico)
COLUNAS_SUSPEITAS = [
    "lmt", "ladprox", "laddist", "diag", "cxmain", "ramus",
    "om1", "om2", "rcaprox", "rcadist", "lvf",
]

COLUNAS_REMOVER = [
    "id", "ccf", "name", "junk",
    "lvx1", "lvx2", "lvx3", "lvx4",
    "cathef", "ekgmo", "ekgday", "ekgyr",
    "cmo", "cday", "cyr",
    "restckm", "exerckm",
    "thalsev", "thalpul", "earlobe", "dummy",
]

DESCRICOES_FEATURES = {
    "age":            "Idade do paciente em anos.",
    "sex":            "Sexo do paciente. 1 = masculino, 0 = feminino.",
    "painloc":        "Local da dor no peito. 1 = regiao central, 0 = outro.",
    "painexer":       "Dor provocada por esforco fisico. 1 = sim, 0 = nao.",
    "relrest":        "Dor aliviada com repouso. 1 = sim, 0 = nao.",
    "cp":             "Tipo de dor no peito: 1=angina tipica, 2=atipica, 3=nao cardiaca, 4=assintomatico.",
    "trestbps":       "Pressao arterial em repouso (mmHg).",
    "htn":            "Hipertensao. 1 = sim, 0 = nao.",
    "chol":           "Colesterol no sangue (mg/dl).",
    "smoke":          "Fumante. 1 = sim, 0 = nao.",
    "cigs":           "Cigarros por dia.",
    "years":          "Anos como fumante.",
    "fbs":            "Acucar em jejum > 120 mg/dl. 1 = sim, 0 = nao.",
    "dm":             "Historico de diabetes. 1 = sim, 0 = nao.",
    "famhist":        "Historico familiar de doenca cardiaca. 1 = sim, 0 = nao.",
    "restecg":        "Eletrocardiograma em repouso: 0=normal, 1=leve, 2=grave.",
    "dig":            "Uso de digitalis. 1 = sim, 0 = nao.",
    "prop":           "Uso de beta-bloqueador. 1 = sim, 0 = nao.",
    "nitr":           "Uso de nitrato. 1 = sim, 0 = nao.",
    "pro":            "Uso de bloqueador de canal de calcio. 1 = sim, 0 = nao.",
    "diuretic":       "Uso de diuretico. 1 = sim, 0 = nao.",
    "proto":          "Protocolo do teste de esforco.",
    "thaldur":        "Duracao do teste de esforco (minutos).",
    "thaltime":       "Momento de deteccao de alteracao cardiaca.",
    "met":            "Capacidade fisica (METs).",
    "thalach":        "Frequencia cardiaca maxima atingida.",
    "thalrest":       "Frequencia cardiaca em repouso.",
    "tpeakbps":       "Pressao sistolica maxima no exercicio.",
    "tpeakbpd":       "Pressao diastolica maxima no exercicio.",
    "trestbpd":       "Pressao diastolica em repouso.",
    "exang":          "Angina induzida por exercicio. 1 = sim, 0 = nao.",
    "xhypo":          "Condicao especifica detectada. 1 = sim, 0 = nao.",
    "oldpeak":        "Depressao ST. Valores altos = maior risco.",
    "slope":          "Inclinacao do segmento ST: 1=ascendente, 2=plano, 3=descendente.",
    "rldv5":          "Medicao eletrica em repouso (derivacao V5).",
    "rldv5e":         "Medicao eletrica durante esforco.",
    "ca":             "Numero de vasos afetados (0-3).",
    "restef":         "Fracao de ejecao em repouso.",
    "restwm":         "Movimento da parede cardiaca em repouso: 0=normal, 1-3=alteracoes.",
    "exeref":         "Fracao de ejecao durante exercicio.",
    "exerwm":         "Movimento da parede cardiaca durante exercicio.",
    "thal":           "Perfusao cardiaca: 3=normal, 6=defeito fixo, 7=defeito reversivel.",
    "num":            "Diagnostico: 0 = sem doenca, 1 = com doenca cardiaca.",
    "lmt":            "Arteria coronaria esquerda principal. [SUSPEITA DE VAZAMENTO]",
    "ladprox":        "Arteria descendente anterior esquerda (proximal). [SUSPEITA DE VAZAMENTO]",
    "laddist":        "Arteria descendente anterior esquerda (distal). [SUSPEITA DE VAZAMENTO]",
    "diag":           "Arteria diagonal. [SUSPEITA DE VAZAMENTO]",
    "cxmain":         "Arteria circunflexa principal. [SUSPEITA DE VAZAMENTO]",
    "ramus":          "Ramo intermediario da coronaria. [SUSPEITA DE VAZAMENTO]",
    "om1":            "Primeiro ramo marginal obtuso. [SUSPEITA DE VAZAMENTO]",
    "om2":            "Segundo ramo marginal obtuso. [SUSPEITA DE VAZAMENTO]",
    "rcaprox":        "Arteria coronaria direita (proximal). [SUSPEITA DE VAZAMENTO]",
    "rcadist":        "Arteria coronaria direita (distal). [SUSPEITA DE VAZAMENTO]",
    "lvf":            "Funcao do ventriculo esquerdo. [SUSPEITA DE VAZAMENTO]",
    "dataset_origem": "Dataset de origem (Cleveland, Hungary, etc).",
}

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
BASE_DIR = f"resultados_{timestamp}"

PASTAS = {
    "histogramas": os.path.join(BASE_DIR, "histogramas"),
    "categoricos": os.path.join(BASE_DIR, "categoricos"),
    "comparacoes": os.path.join(BASE_DIR, "comparacoes"),
    "correlacao":  os.path.join(BASE_DIR, "correlacao"),
    "ml":          os.path.join(BASE_DIR, "machine_learning"),
    "embeddings":  os.path.join(BASE_DIR, "embeddings"),
    "sae":         os.path.join(BASE_DIR, "sae"),
    "descricao":   os.path.join(BASE_DIR, "descricao"),
}

for pasta in PASTAS.values():
    os.makedirs(pasta, exist_ok=True)


# ==============================================================
# FUNÇÕES AUXILIARES
# ==============================================================

def salvar_plot(nome, pasta):
    caminho = os.path.join(pasta, f"{nome}.png")
    plt.savefig(caminho, bbox_inches="tight")
    plt.close()


def gerar_pdf_descricao(caminho_saida):
    if os.path.exists(caminho_saida):
        print("PDF ja existe, pulando...")
        return
    print("Gerando PDF de descricao do dataset...")
    styles = getSampleStyleSheet()
    elementos = []
    elementos.append(Paragraph("<b>Descricao do Dataset de Doenca Cardiaca</b>", styles["Heading1"]))
    elementos.append(Spacer(1, 12))
    elementos.append(Paragraph(
        "Descricao das variaveis utilizadas no dataset unificado (Cleveland, Hungarian, Long Beach, Switzerland).",
        styles["BodyText"]
    ))
    elementos.append(Spacer(1, 12))
    for col, desc in DESCRICOES_FEATURES.items():
        elementos.append(Paragraph(f"<b>{col}</b>", styles["Heading3"]))
        elementos.append(Paragraph(desc, styles["BodyText"]))
        elementos.append(Spacer(1, 6))
    doc = SimpleDocTemplate(caminho_saida)
    doc.build(elementos)
    print(f"PDF salvo: {caminho_saida}")


def treinar_modelos(X_data, y_data, modelos, skf, pasta_saida, prefixo):
    """Treina todos os modelos via cross-validation. Retorna dict de métricas."""
    resultados = {}
    for nome, modelo in modelos.items():
        print(f"\n  Treinando: {nome}")
        n_jobs = 1 if nome == "TabPFN" else -1
        y_pred = cross_val_predict(modelo, X_data, y_data, cv=skf, n_jobs=n_jobs)
        metricas = {
            "f1":  f1_score(y_data, y_pred),
            "acc": accuracy_score(y_data, y_pred),
            "roc": roc_auc_score(y_data, y_pred),
        }
        resultados[nome] = metricas
        print(f"    F1: {metricas['f1']:.4f} | Acc: {metricas['acc']:.4f} | ROC: {metricas['roc']:.4f}")

        # Matriz de confusão
        cm = confusion_matrix(y_data, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Matriz de Confusao - {nome}\n({prefixo})")
        plt.xlabel("Previsto")
        plt.ylabel("Real")
        salvar_plot(f"cm_{prefixo}_{nome.replace(' ', '_')}", pasta_saida)

        # Classification report
        report = classification_report(y_data, y_pred)
        with open(os.path.join(pasta_saida, f"report_{prefixo}_{nome.replace(' ', '_')}.txt"), "w", encoding="utf-8") as f:
            f.write(f"=== {nome} - {prefixo} ===\n\n")
            f.write(f"F1:  {metricas['f1']:.4f}\n")
            f.write(f"Acc: {metricas['acc']:.4f}\n")
            f.write(f"ROC: {metricas['roc']:.4f}\n\n")
            f.write(report)
    return resultados


def grafico_comparativo_cenarios(resultados_por_cenario, modelos_nomes, titulo, nome_arquivo, pasta):
    """Gráfico de barras comparando dois cenários para F1, Acc e ROC."""
    cenarios = list(resultados_por_cenario.keys())
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    x = np.arange(len(modelos_nomes))
    w = 0.35

    for ax, metrica in zip(axes, ["f1", "acc", "roc"]):
        scores_a = [resultados_por_cenario[cenarios[0]].get(n, {}).get(metrica, 0) for n in modelos_nomes]
        scores_b = [resultados_por_cenario[cenarios[1]].get(n, {}).get(metrica, 0) for n in modelos_nomes]

        b1 = ax.bar(x - w/2, scores_a, w, label=cenarios[0])
        b2 = ax.bar(x + w/2, scores_b, w, label=cenarios[1])
        ax.set_ylim(0, 1)
        ax.set_title(metrica.upper())
        ax.set_xticks(x)
        ax.set_xticklabels(modelos_nomes, rotation=15, ha="right", fontsize=8)
        ax.legend(fontsize=7)

        for bar, v in zip(list(b1) + list(b2), scores_a + scores_b):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)

    plt.suptitle(titulo)
    plt.tight_layout()
    salvar_plot(nome_arquivo, pasta)


def avaliar_nos_embeddings(X_emb, y_labels, nome_repr):
    """Treina modelos clássicos em representações embeddadas."""
    resultados = {}
    skf_emb = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    modelos_emb = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=RANDOM_STATE, verbosity=0,
        ),
    }
    print(f"\n  [{nome_repr}]")
    for nome_m, modelo_m in modelos_emb.items():
        y_pred = cross_val_predict(modelo_m, X_emb, y_labels, cv=skf_emb, n_jobs=-1)
        resultados[nome_m] = {
            "f1":  f1_score(y_labels, y_pred),
            "acc": accuracy_score(y_labels, y_pred),
            "roc": roc_auc_score(y_labels, y_pred),
        }
        m = resultados[nome_m]
        print(f"    {nome_m:22s} | F1: {m['f1']:.4f} | Acc: {m['acc']:.4f} | ROC: {m['roc']:.4f}")
    return resultados


def treinar_sae(embeddings, latent_dim=16, epochs=200, batch_size=32, l1_lambda=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    X_t = torch.tensor(embeddings, dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_t), batch_size=batch_size, shuffle=True)
    sae = SparseAutoencoder(input_dim=embeddings.shape[1], latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(sae.parameters(), lr=1e-3)
    mse = nn.MSELoss()
    perdas = []
    for epoch in range(epochs):
        sae.train()
        total = 0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            rec, z = sae(batch)
            loss = mse(rec, batch) + l1_lambda * torch.mean(torch.abs(z))
            loss.backward()
            optimizer.step()
            total += loss.item()
        perdas.append(total / len(loader))
        if (epoch + 1) % 50 == 0:
            print(f"  Epoca {epoch+1}/{epochs} - Loss: {perdas[-1]:.6f}")
    sae.eval()
    with torch.no_grad():
        rec, codigos = sae(X_t.to(device))
    return sae, codigos.cpu().numpy(), rec.cpu().numpy(), perdas


# ==============================================================
# 1. CARREGAR E LIMPAR DADOS
# ==============================================================

print(f"\n{'='*50}")
print("1. CARREGANDO E LIMPANDO DADOS")
print(f"{'='*50}")

df = pd.read_csv(CAMINHO_CSV)
print(f"Shape original: {df.shape}")

coluna_origem = "dataset_origem" if "dataset_origem" in df.columns else None

for col in df.columns:
    if col != coluna_origem:
        df[col] = pd.to_numeric(df[col], errors="coerce")

colunas_vazias = [col for col in df.columns if df[col].isna().all()]
df = df.drop(columns=colunas_vazias)
if colunas_vazias:
    print(f"Colunas vazias removidas: {colunas_vazias}")

df = df.drop(columns=[c for c in COLUNAS_REMOVER if c in df.columns])

colunas_numericas = df.select_dtypes(include=["float64", "int64"]).columns.tolist()
if "num" in colunas_numericas:
    colunas_numericas.remove("num")

colunas_categoricas = [col for col in colunas_numericas if df[col].nunique() < 10]
colunas_numericas   = [col for col in colunas_numericas if col not in colunas_categoricas]

df[colunas_numericas] = df[colunas_numericas].fillna(df[colunas_numericas].median())
for col in colunas_categoricas:
    moda = df[col].mode()
    if not moda.empty:
        df[col] = df[col].fillna(moda[0])

df["num"] = (df["num"] > 0).astype(int)

print(f"Shape apos limpeza: {df.shape}")
print(f"Distribuicao do target:\n{df['num'].value_counts()}")


# ==============================================================
# 2. PDF DE DESCRIÇÃO
# ==============================================================

gerar_pdf_descricao(os.path.join(PASTAS["descricao"], "descricao_dataset.pdf"))


# ==============================================================
# 3. EDA
# ==============================================================

print(f"\n{'='*50}")
print("3. ANALISE EXPLORATORIA (EDA)")
print(f"{'='*50}")

df[colunas_numericas].hist(figsize=(18, 14))
plt.suptitle("Distribuicao das Variaveis Numericas")
salvar_plot("histogramas", PASTAS["histogramas"])

plt.figure(figsize=(6, 4))
sns.countplot(x="num", data=df)
plt.title("Distribuicao do Target (0=Saudavel, 1=Doente)")
salvar_plot("target", PASTAS["categoricos"])

if coluna_origem:
    plt.figure(figsize=(8, 5))
    sns.countplot(x="dataset_origem", hue="num", data=df)
    plt.title("Doenca por Dataset de Origem")
    salvar_plot("doenca_por_origem", PASTAS["categoricos"])

for col in colunas_numericas:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x="num", y=col, data=df)
    plt.title(f"{col} vs Doenca")
    salvar_plot(f"{col}_boxplot", PASTAS["comparacoes"])

for col in colunas_categoricas:
    plt.figure(figsize=(6, 4))
    sns.countplot(x=col, hue="num", data=df)
    plt.title(f"{col} vs Doenca")
    salvar_plot(f"{col}_count", PASTAS["categoricos"])

df_numerico = df.select_dtypes(include=["int64", "float64"])
corr = df_numerico.corr()

plt.figure(figsize=(14, 10))
sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.5)
plt.title("Mapa de Correlacao")
salvar_plot("correlacao_completa", PASTAS["correlacao"])

if "num" in corr.columns:
    corr_target = corr["num"].sort_values(ascending=False)
    plt.figure(figsize=(8, 6))
    corr_target.drop("num").head(15).plot(kind="bar")
    plt.title("Top 15 Variaveis Correlacionadas com Doenca Cardiaca")
    plt.tight_layout()
    salvar_plot("top_correlacoes", PASTAS["correlacao"])

print("EDA concluida.")


# ==============================================================
# 4. DEFINIR FEATURES, CENÁRIOS E MODELOS
# ==============================================================

X = df.drop(columns=["num", "dataset_origem"], errors="ignore")
y = df["num"]

colunas_removidas = [c for c in COLUNAS_SUSPEITAS if c in X.columns]
X_sem_vazamento = X.drop(columns=colunas_removidas)

print(f"\nFeatures - completo:      {X.shape[1]}")
print(f"Features - sem vazamento: {X_sem_vazamento.shape[1]}")
print(f"Colunas removidas:        {colunas_removidas}")

modelos = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=RANDOM_STATE, verbosity=0,
    ),
    "TabPFN": TabPFNClassifier(),
}

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)


# ==============================================================
# 5. MACHINE LEARNING — DOIS CENÁRIOS
# ==============================================================

print(f"\n{'='*50}")
print("5. MACHINE LEARNING - COMPARACAO DE CENARIOS")
print(f"{'='*50}")

cenarios = {
    "Completo":      X,
    "Sem_Vazamento": X_sem_vazamento,
}

resultados_por_cenario = {}

for nome_cenario, X_cenario in cenarios.items():
    print(f"\n--- Cenario: {nome_cenario} ({X_cenario.shape[1]} features) ---")
    resultados_por_cenario[nome_cenario] = treinar_modelos(
        X_cenario, y, modelos, skf, PASTAS["ml"], nome_cenario
    )

grafico_comparativo_cenarios(
    resultados_por_cenario,
    list(modelos.keys()),
    titulo="Completo vs Sem Vazamento - F1 / Acc / ROC",
    nome_arquivo="comparacao_cenarios",
    pasta=PASTAS["ml"],
)

linhas_cenarios = []
for nome_cenario, res in resultados_por_cenario.items():
    for nome_m, m in res.items():
        linhas_cenarios.append({
            "Cenario": nome_cenario,
            "Modelo":  nome_m,
            "F1":      m["f1"],
            "Acc":     m["acc"],
            "ROC":     m["roc"],
        })

df_cenarios = pd.DataFrame(linhas_cenarios)
df_cenarios.to_csv(os.path.join(PASTAS["ml"], "comparacao_cenarios.csv"), index=False)

print("\n=== RESUMO DOS CENARIOS ===")
print(df_cenarios.to_string(index=False))


# ==============================================================
# 6. EXTRAIR EMBEDDINGS DO TABPFN (cenário sem vazamento)
# ==============================================================

print(f"\n{'='*50}")
print("6. EXTRAINDO EMBEDDINGS TABPFN (sem vazamento)")
print(f"{'='*50}")

X_train, X_test, y_train, y_test = train_test_split(
    X_sem_vazamento, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print(f"Train: {X_train.shape} | Test: {X_test.shape}")

clf_emb = TabPFNClassifier()
clf_emb.fit(X_train, y_train)

extrator = TabPFNEmbedding(tabpfn_clf=clf_emb, n_fold=N_FOLDS)
embeddings_np = extrator.get_embeddings(X_train, y_train, X_test, data_source="test")

print(f"Shape embeddings brutos: {embeddings_np.shape}")

if embeddings_np.ndim == 3:
    embeddings_np = embeddings_np.mean(axis=0)
    print(f"Shape apos media dos folds: {embeddings_np.shape}")

scaler_emb = StandardScaler()
embeddings_scaled = scaler_emb.fit_transform(embeddings_np)

df_emb = pd.DataFrame(
    embeddings_scaled,
    columns=[f"emb_{i}" for i in range(embeddings_scaled.shape[1])]
)
df_emb["target"] = y_test.values
df_emb.to_csv(os.path.join(PASTAS["embeddings"], "tabpfn_embeddings.csv"), index=False)

pca_viz = PCA(n_components=2)
emb_pca2d = pca_viz.fit_transform(embeddings_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=emb_pca2d[:, 0], y=emb_pca2d[:, 1], hue=y_test.values, palette="Set1")
plt.title("Embeddings TabPFN - PCA 2D (sem vazamento)")
plt.xlabel("PC 1")
plt.ylabel("PC 2")
salvar_plot("tabpfn_embeddings_pca2d", PASTAS["embeddings"])

print(f"Embeddings salvos. Shape: {embeddings_scaled.shape}")


# ==============================================================
# 7. SPARSE AUTOENCODER (SAE)
# ==============================================================

print(f"\n{'='*50}")
print("7. SPARSE AUTOENCODER (SAE)")
print(f"{'='*50}")


class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


sae, sae_codes, sae_rec, sae_perdas = treinar_sae(
    embeddings_scaled,
    latent_dim=SAE_LATENT_DIM,
    epochs=SAE_EPOCHS,
    batch_size=SAE_BATCH_SIZE,
    l1_lambda=SAE_L1_LAMBDA,
)

print(f"Shape SAE codes: {sae_codes.shape}")

df_sae = pd.DataFrame(sae_codes, columns=[f"sae_{i}" for i in range(sae_codes.shape[1])])
df_sae["target"] = y_test.values
df_sae.to_csv(os.path.join(PASTAS["sae"], "sae_codes.csv"), index=False)

plt.figure(figsize=(8, 5))
plt.plot(sae_perdas)
plt.title("Treinamento do Sparse Autoencoder - Loss")
plt.xlabel("Epoca")
plt.ylabel("Loss")
plt.grid(True, alpha=0.3)
salvar_plot("sae_loss", PASTAS["sae"])

sae_2d = PCA(n_components=2).fit_transform(sae_codes)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=sae_2d[:, 0], y=sae_2d[:, 1], hue=y_test.values, palette="Set1")
plt.title("Codigos SAE - PCA 2D")
plt.xlabel("PC 1")
plt.ylabel("PC 2")
salvar_plot("sae_pca2d", PASTAS["sae"])

ativacao_media = np.mean(np.abs(sae_codes), axis=0)
plt.figure(figsize=(10, 4))
plt.bar(range(SAE_LATENT_DIM), ativacao_media)
plt.title("Ativacao Media por Neuronio SAE")
plt.xlabel("Neuronio (conceito latente)")
plt.ylabel("Ativacao media |z|")
plt.xticks(range(SAE_LATENT_DIM))
salvar_plot("sae_ativacao_media", PASTAS["sae"])

print("SAE concluido.")


# ==============================================================
# 8. DICTIONARY LEARNING
# ==============================================================

print(f"\n{'='*50}")
print("8. DICTIONARY LEARNING")
print(f"{'='*50}")

dl = DictionaryLearning(
    n_components=SAE_LATENT_DIM,
    alpha=1.0,
    max_iter=500,
    random_state=RANDOM_STATE,
    fit_algorithm="lars",
    transform_algorithm="lasso_lars",
)

dl_codes = dl.fit_transform(embeddings_scaled)
print(f"Shape DL codes: {dl_codes.shape}")

df_dl = pd.DataFrame(dl_codes, columns=[f"dl_{i}" for i in range(dl_codes.shape[1])])
df_dl["target"] = y_test.values
df_dl.to_csv(os.path.join(PASTAS["sae"], "dl_codes.csv"), index=False)

dl_2d = PCA(n_components=2).fit_transform(dl_codes)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=dl_2d[:, 0], y=dl_2d[:, 1], hue=y_test.values, palette="Set1")
plt.title("Dictionary Learning - PCA 2D")
plt.xlabel("PC 1")
plt.ylabel("PC 2")
salvar_plot("dl_pca2d", PASTAS["sae"])

sparsidade_sae = np.mean(sae_codes == 0)
sparsidade_dl  = np.mean(dl_codes == 0)
print(f"Esparsidade SAE: {sparsidade_sae:.3f}")
print(f"Esparsidade DL:  {sparsidade_dl:.3f}")

with open(os.path.join(PASTAS["sae"], "comparacao_esparsidade.txt"), "w", encoding="utf-8") as f:
    f.write("=== COMPARACAO DE ESPARSIDADE ===\n\n")
    f.write(f"SAE (Sparse Autoencoder): {sparsidade_sae:.4f}\n")
    f.write(f"Dictionary Learning:      {sparsidade_dl:.4f}\n")


# ==============================================================
# 9. RE-TREINAMENTO NOS EMBEDDINGS
# ==============================================================

print(f"\n{'='*50}")
print("9. RE-TREINAMENTO NOS EMBEDDINGS")
print(f"{'='*50}")

resultados_sae = avaliar_nos_embeddings(sae_codes, y_test.values, "SAE")
resultados_dl  = avaliar_nos_embeddings(dl_codes,  y_test.values, "Dictionary Learning")



# ==============================================================
# 10. TCAV — Testing with Concept Activation Vectors
# ==============================================================

print(f"\n{'='*50}")
print("10. TCAV - CONCEPT ACTIVATION VECTORS")
print(f"{'='*50}")

from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import train_test_split as tts

pasta_tcav = os.path.join(BASE_DIR, "tcav")
os.makedirs(pasta_tcav, exist_ok=True)

# --------------------------------------------------------------
# DEFINIR CONCEITOS CLÍNICOS
# Cada conceito é definido por uma condição nas features originais
# do conjunto de teste (X_test, sem vazamento)
# --------------------------------------------------------------

# Resetar índice para garantir alinhamento com embeddings
X_test_reset = X_test.reset_index(drop=True)
y_test_reset  = y_test.reset_index(drop=True)

conceitos = {
    "Hipertensao":       X_test_reset["htn"] == 1          if "htn"     in X_test_reset.columns else None,
    "Colesterol_Alto":   X_test_reset["chol"] > X_test_reset["chol"].median() if "chol" in X_test_reset.columns else None,
    "Angina_Tipica":     X_test_reset["cp"] == 1           if "cp"      in X_test_reset.columns else None,
    "Diabetes":          X_test_reset["dm"] == 1           if "dm"      in X_test_reset.columns else None,
    "Fumante":           X_test_reset["smoke"] == 1        if "smoke"   in X_test_reset.columns else None,
    "Angina_Exercicio":  X_test_reset["exang"] == 1        if "exang"   in X_test_reset.columns else None,
    "Hist_Familiar":     X_test_reset["famhist"] == 1      if "famhist" in X_test_reset.columns else None,
    "FC_Alta":           X_test_reset["thalach"] > X_test_reset["thalach"].median() if "thalach" in X_test_reset.columns else None,
}

# Remover conceitos que não estão disponíveis no dataset
conceitos = {k: v for k, v in conceitos.items() if v is not None}
print(f"Conceitos definidos: {list(conceitos.keys())}")


# --------------------------------------------------------------
# FUNÇÃO TCAV
# Para cada conceito:
#   1. Separa amostras positivas (têm o conceito) e negativas
#   2. Treina classificador linear no espaço de embeddings
#   3. O vetor de pesos é o CAV
#   4. Calcula TCAV score: proporção de amostras doentes
#      cuja predição muda na direção do conceito
# --------------------------------------------------------------

def calcular_tcav(embeddings, y_labels, mascara_conceito, nome_conceito, n_repeticoes=10):
    """
    Calcula o TCAV score para um conceito.

    Retorna:
        tcav_score: valor entre 0 e 1 (quanto o conceito influencia predições positivas)
        cav: vetor de ativação do conceito (direção no espaço de embeddings)
        acuracia_cav: qualidade do classificador de conceito
    """
    positivos = np.where(mascara_conceito.values)[0]
    negativos = np.where(~mascara_conceito.values)[0]

    min_amostras = min(len(positivos), len(negativos))

    if min_amostras < 5:
        print(f"  [{nome_conceito}] Amostras insuficientes ({min_amostras}), pulando.")
        return None, None, None

    tcav_scores = []
    acuracias   = []

    for _ in range(n_repeticoes):
        # Balancear classes aleatoriamente
        idx_pos = np.random.choice(positivos, min_amostras, replace=False)
        idx_neg = np.random.choice(negativos, min_amostras, replace=False)
        idx_all = np.concatenate([idx_pos, idx_neg])

        X_cav = embeddings[idx_all]
        y_cav = np.array([1] * min_amostras + [0] * min_amostras)

        # Split para avaliar qualidade do CAV
        X_tr, X_val, y_tr, y_val = tts(X_cav, y_cav, test_size=0.3, random_state=None)

        clf_cav = LR(max_iter=1000, random_state=None)
        clf_cav.fit(X_tr, y_tr)
        acuracias.append(clf_cav.score(X_val, y_val))

        # CAV = vetor de pesos do classificador linear
        cav = clf_cav.coef_[0]
        cav = cav / (np.linalg.norm(cav) + 1e-8)  # normalizar

        # TCAV score: para amostras doentes, verificar se
        # gradiente na direção do CAV é positivo
        # Aproximação: produto interno entre embedding e CAV
        doentes = np.where(y_labels == 1)[0]
        if len(doentes) == 0:
            continue

        emb_doentes = embeddings[doentes]
        derivadas   = emb_doentes @ cav  # produto interno
        tcav_scores.append(np.mean(derivadas > 0))

    if not tcav_scores:
        return None, None, None

    return (
        float(np.mean(tcav_scores)),
        cav,
        float(np.mean(acuracias)),
    )


# --------------------------------------------------------------
# CALCULAR TCAV NOS EMBEDDINGS ORIGINAIS (512d)
# e nos códigos SAE (16d)
# --------------------------------------------------------------

resultados_tcav = {}

for nome_repr, emb_matrix in [("Embeddings_TabPFN", embeddings_scaled), ("SAE", sae_codes)]:
    print(f"\n  [{nome_repr}]")
    resultados_tcav[nome_repr] = {}

    for nome_conceito, mascara in conceitos.items():
        score, cav, acc_cav = calcular_tcav(
            emb_matrix,
            y_test_reset.values,
            mascara,
            nome_conceito,
            n_repeticoes=20,
        )

        if score is not None:
            resultados_tcav[nome_repr][nome_conceito] = {
                "tcav_score":   score,
                "acuracia_cav": acc_cav,
            }
            print(f"    {nome_conceito:20s} | TCAV: {score:.3f} | Acc CAV: {acc_cav:.3f}")
        else:
            print(f"    {nome_conceito:20s} | insuficiente")


# --------------------------------------------------------------
# GRÁFICO: TCAV scores por conceito — Embeddings vs SAE
# --------------------------------------------------------------

conceitos_comuns = [
    c for c in conceitos.keys()
    if c in resultados_tcav.get("Embeddings_TabPFN", {})
    and c in resultados_tcav.get("SAE", {})
]

if conceitos_comuns:
    scores_emb = [resultados_tcav["Embeddings_TabPFN"][c]["tcav_score"] for c in conceitos_comuns]
    scores_sae = [resultados_tcav["SAE"][c]["tcav_score"] for c in conceitos_comuns]

    x = np.arange(len(conceitos_comuns))
    w = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    b1 = ax.bar(x - w/2, scores_emb, w, label="Embeddings TabPFN")
    b2 = ax.bar(x + w/2, scores_sae, w, label="SAE (16d)")

    ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="Chance (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(conceitos_comuns, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("TCAV Score")
    ax.set_title("TCAV Score por Conceito Clinico\n(valores > 0.5 indicam influencia positiva na predicao de doenca)")
    ax.legend()

    for bar, v in zip(list(b1) + list(b2), scores_emb + scores_sae):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)

    plt.tight_layout()
    salvar_plot("tcav_scores", pasta_tcav)

# --------------------------------------------------------------
# GRÁFICO: Qualidade dos CAVs (acurácia do classificador de conceito)
# Um CAV com acurácia > 0.6 é considerado confiável
# --------------------------------------------------------------

if conceitos_comuns:
    accs_emb = [resultados_tcav["Embeddings_TabPFN"][c]["acuracia_cav"] for c in conceitos_comuns]
    accs_sae = [resultados_tcav["SAE"][c]["acuracia_cav"] for c in conceitos_comuns]

    fig, ax = plt.subplots(figsize=(12, 5))
    b1 = ax.bar(x - w/2, accs_emb, w, label="Embeddings TabPFN")
    b2 = ax.bar(x + w/2, accs_sae, w, label="SAE (16d)")

    ax.axhline(0.6, color="orange", linestyle="--", linewidth=1, label="Limiar confiavel (0.6)")
    ax.axhline(0.5, color="red",    linestyle="--", linewidth=1, label="Chance (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(conceitos_comuns, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Acuracia do CAV")
    ax.set_title("Qualidade dos CAVs por Conceito\n(acuracia > 0.6 = conceito linearmente separavel no espaco de embeddings)")
    ax.legend()

    plt.tight_layout()
    salvar_plot("tcav_qualidade_cav", pasta_tcav)

# --------------------------------------------------------------
# SALVAR RESULTADOS EM CSV
# --------------------------------------------------------------

linhas_tcav = []
for nome_repr, res in resultados_tcav.items():
    for nome_conceito, vals in res.items():
        linhas_tcav.append({
            "Representacao": nome_repr,
            "Conceito":      nome_conceito,
            "TCAV_Score":    vals["tcav_score"],
            "Acuracia_CAV":  vals["acuracia_cav"],
        })

df_tcav = pd.DataFrame(linhas_tcav)
df_tcav.to_csv(os.path.join(pasta_tcav, "tcav_resultados.csv"), index=False)

print(f"\nResultados TCAV salvos em: {pasta_tcav}")
print(df_tcav.to_string(index=False))




# ==============================================================
# 11 COMPARAÇÃO FINAL: SEM VAZAMENTO vs SAE vs DL
# ==============================================================

print(f"\n{'='*50}")
print("11. COMPARACAO FINAL")
print(f"{'='*50}")

nomes_modelos_emb = ["Logistic Regression", "Random Forest", "XGBoost"]

linhas_final = []
for nome_m in nomes_modelos_emb:
    sv = resultados_por_cenario["Sem_Vazamento"].get(nome_m, {})
    s  = resultados_sae.get(nome_m, {})
    d  = resultados_dl.get(nome_m, {})
    linhas_final.append({
        "Modelo":            nome_m,
        "F1 Sem_Vazamento":  sv.get("f1",  None),
        "F1 SAE":            s.get("f1",   None),
        "F1 DL":             d.get("f1",   None),
        "ROC Sem_Vazamento": sv.get("roc", None),
        "ROC SAE":           s.get("roc",  None),
        "ROC DL":            d.get("roc",  None),
    })

df_final = pd.DataFrame(linhas_final)
df_final.to_csv(os.path.join(PASTAS["ml"], "comparacao_final.csv"), index=False)
print("\n" + df_final.to_string(index=False))

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(df_final))
w = 0.25

b1 = ax.bar(x - w,   df_final["F1 Sem_Vazamento"], w, label="Sem Vazamento")
b2 = ax.bar(x,       df_final["F1 SAE"],            w, label="SAE")
b3 = ax.bar(x + w,   df_final["F1 DL"],             w, label="Dict. Learning")

ax.set_xticks(x)
ax.set_xticklabels(df_final["Modelo"], rotation=10)
ax.set_ylim(0, 1)
ax.set_ylabel("F1-score")
ax.set_title("F1-score: Sem Vazamento vs SAE vs Dictionary Learning")
ax.legend()

for bar in ax.patches:
    h = bar.get_height()
    if h and h > 0:
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.3f}", ha="center", fontsize=8)

plt.tight_layout()
salvar_plot("comparacao_final_f1", PASTAS["ml"])

print(f"\nTodos os resultados salvos em: {BASE_DIR}")
