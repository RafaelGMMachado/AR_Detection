import numpy as np
from sklearn.decomposition import PCA
import json
import glob
import joblib
import os

# Caminho para salvar o modelo PCA
pca_model_path = 'modelo_pca_bordas.pkl'

# Caminho dos arquivos JSON
paths = glob.glob('dataset/raw/train/caracteristicas/acao_autorizada/*.json')

caracteristicas_lista = []

# Número esperado de características
num_features = 74740  

# Carregando várias amostras
for path in paths[:360]:  # Pegando até 360 arquivos
    with open(path, 'r', encoding='utf-8') as arquivo:
        caracteristicas = json.load(arquivo)
        vetor = np.array(caracteristicas[1])  # Pegando os dados

        # Ajustando tamanho do vetor
        if vetor.shape[0] > num_features:
            vetor = vetor[:num_features]  # Corta o excesso
        elif vetor.shape[0] < num_features:
            vetor = np.pad(vetor, (0, num_features - vetor.shape[0]), mode='constant')  # Preenche com zeros

        caracteristicas_lista.append(vetor)

# Convertendo para matriz numpy (agora com forma fixa)
X = np.array(caracteristicas_lista)  # Deve ser (360, 74740)

# Repetindo as 360 amostras 10 vezes para totalizar 3600
X_repeated = np.tile(X, (10, 1))  # Forma final será (3600, 74740)
############ REMOVER QUANDO TIVER O BANCO COMPLETO

# Verifica se o modelo PCA já foi salvo
if os.path.exists(pca_model_path):
    print("Carregando modelo PCA salvo...")
    pca = joblib.load(pca_model_path)
else:
    print("Treinando novo modelo PCA...")
    pca = PCA(n_components=3600)
    pca.fit(X_repeated)
    joblib.dump(pca, pca_model_path)  # Salvar o modelo treinado
    print("Modelo PCA salvo com sucesso!")

# Aplicando PCA
X_reduced = pca.transform(X)

print("Nova forma dos dados reduzidos:", X_reduced.shape)  # Deve ser (360, 360)
