import cv2
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import ConvLSTM2D, BatchNormalization, Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from PIL import Image
import json
import joblib

K.clear_session()

def extrair_caracteristicas_json(json_path):
    with open(json_path, 'r', encoding='utf-8') as arquivo:
        caracteristicas = json.load(arquivo)

    """
    valores = []

    # Função recursiva para lidar com estruturas aninhadas
    def extrair_recursivo(dado):
        if isinstance(dado, list):
            for item in dado:
                extrair_recursivo(item)
        elif isinstance(dado, dict):
            for chave, valor in dado.items():
                valores.append(valor)  # Adiciona o valor no vetor de valores
                extrair_recursivo(valor)  # Chama recursivamente caso o valor seja um objeto ou lista

    # Iniciar o processo de extração
    extrair_recursivo(caracteristicas)
    """

    return caracteristicas

# Função para carregar vídeos da pasta
def load_videos_from_folder(folder_path, target_height, target_width, max_frames=100):
    pca = joblib.load('modelo_pca_bordas.pkl')

    subfolders = ['acao_autorizada']
                  
    X = []
    y = []
    
    label_map = {'acao_autorizada': 0}
    
    for subfolder in subfolders:
        subfolder_path = os.path.join(folder_path, subfolder)
        
        if not os.path.isdir(subfolder_path): continue
        
        list_frames = [f for f in os.listdir(subfolder_path) if f.endswith(('.jpg'))]
        
        # Organizar os frames em grupos (sequências)
        frames = []
        
        for frame_path in list_frames:
            path = os.path.join(subfolder_path, frame_path)
            
            frame = Image.open(path).convert('RGB')
            frame = frame.resize((target_width, target_height))
            frame_np = np.array(frame)

            #print(frame_np)

            caracteristicas = extrair_caracteristicas_json(path.replace("imagens", "caracteristicas").replace(".jpg", ".json"))

            num_linhas = frame_np.shape[0]
            for i, caracteristica in enumerate(caracteristicas):
                caracteristica = np.array(caracteristica)

                if caracteristica.shape[0] == 0:
                    caracteristica = np.pad(caracteristica, (0, num_linhas), mode='constant')  # Preenche com zeros
                    caracteristica = caracteristica.reshape(-1, 1)  # Transformando para (60, 1)
                    caracteristica = np.tile(caracteristica, (60, 1, 1))  # Replicando para (60, 60, 1)

                elif i == 0:
                    if caracteristica.shape[0] < num_linhas:
                        caracteristica = np.pad(caracteristica, (0, num_linhas - caracteristica.shape[0]), mode='constant')  # Preenche com zeros
                    if caracteristica.shape[0] > num_linhas:
                        caracteristica = caracteristica[:num_linhas]

                    caracteristica = caracteristica.reshape(-1, 1)  # Transformando para (60, 1)
                    caracteristica = np.tile(caracteristica, (60, 1, 1))  # Replicando para (60, 60, 1)

                elif i == 1:
                    # Ajustando tamanho do vetor
                    if caracteristica.shape[0] > 74740:
                        caracteristica = caracteristica[:74740]  # Corta o excesso
                    elif caracteristica.shape[0] < 74740:
                        caracteristica = np.pad(caracteristica, (0, 74740 - caracteristica.shape[0]), mode='constant')  # Preenche com zeros
                    
                    caracteristica = caracteristica.reshape(1, -1) 
                    caracteristica = pca.transform(caracteristica)
                    caracteristica = caracteristica.reshape(60, 60, 1)

                elif i == 3:
                    caracteristica = np.swapaxes(caracteristica, 1, 2)

                    if caracteristica.shape[0] < num_linhas:
                        pad_x = num_linhas - caracteristica.shape[0]
                        caracteristica = np.pad(caracteristica, ((0, pad_x), (0, 0), (0, 0)), mode='constant')

                    if caracteristica.shape[1] < num_linhas:
                        pad_y = num_linhas - caracteristica.shape[1]
                        caracteristica = np.pad(caracteristica, ((0, 0), (0, pad_y), (0, 0)), mode='constant')

                else:
                    if caracteristica.shape[0] < 3600:
                        caracteristica = np.pad(caracteristica, (0, 3600 - caracteristica.shape[0]), mode='constant')  # Preenche com zeros
                    if caracteristica.shape[0] > 3600:
                        caracteristica = caracteristica[:3600]
                    caracteristica = caracteristica.reshape(60, 60, 1)

                # Agora usamos np.concatenate para adicionar esses valores como uma nova dimensão (no eixo 2)
                frame_np = np.concatenate((frame_np, caracteristica), axis=-1)
            # print(frame_with_features)
            frames.append(frame_np)
            
            # Quando atingimos o número máximo de frames, tratamos como um vídeo
            if len(frames) == max_frames:
                X.append(np.array(frames))
                y.append(label_map[subfolder])
                frames = []  # Limpar a lista para a próxima sequência
    
    X = np.array(X)
    y = np.array(y)
    
    # Normalizar os dados (se necessário)
    X = X / 255.0  # Opcional, se necessário normalizar
    
    return X, y

# Definindo parâmetros
video_folder = 'dataset/raw/train/imagens'
target_height = 60
target_width = 60
# Carregar vídeos e rótulos
X_train, y_train = load_videos_from_folder(video_folder, target_height, target_width)

print(X_train)
print(y_train)

# Construir o modelo ConvLSTM
model = Sequential()

model.add(ConvLSTM2D(filters=64, kernel_size=(3, 3), padding='same', return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2], X_train.shape[3], 7)))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(ConvLSTM2D(filters=64, kernel_size=(3, 3), padding='same', return_sequences=False))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))  # Dropout para evitar overfitting
model.add(Dense(4, activation='softmax'))

model.compile(optimizer=Adam(), loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Resumo do modelo
model.summary()

# Treinar o modelo
history = model.fit(X_train, y_train, batch_size=2, epochs=10, validation_split=0.2)

# Salvar o modelo
model.save('conv_lstm_model.h5')

# Carregar o modelo
# model = tf.keras.models.load_model('conv_lstm_model.h5')