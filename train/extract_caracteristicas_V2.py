import cv2
import os
import numpy as np
from ultralytics import YOLO
import openpifpaf
import matplotlib.pyplot as plt
import math
import json

from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt

def distancia_entre_articulacoes(ponto1, ponto2):
    # Desempacota as coordenadas de cada ponto
    x1, y1 = ponto1
    x2, y2 = ponto2
    
    # Calcula a distância utilizando a fórmula da distância euclidiana
    distancia = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    return distancia

def angulo_entre_articulacoes(vetor1, vetor2):
    # Desempacota as coordenadas dos vetores
    x1, y1 = vetor1
    x2, y2 = vetor2
    
    # Calcula o produto escalar
    produto_escalar = x1 * x2 + y1 * y2
    
    # Calcula a magnitude de cada vetor
    magnitude_vetor1 = math.sqrt(x1**2 + y1**2)
    magnitude_vetor2 = math.sqrt(x2**2 + y2**2)
    
    # Evita divisão por zero
    if magnitude_vetor1 == 0 or magnitude_vetor2 == 0:
        raise ValueError("A magnitude de um dos vetores é zero, o que torna o cálculo do ângulo inválido.")
    
    # Calcula o cosseno do ângulo
    cos_theta = produto_escalar / (magnitude_vetor1 * magnitude_vetor2)
    
    # Limita o valor de cos_theta para estar no intervalo [-1, 1]
    cos_theta = max(-1.0, min(1.0, cos_theta))
    
    # Calcula o ângulo em radianos
    angulo_radianos = math.acos(cos_theta)
    
    # Converte para graus, se necessário
    angulo_graus = math.degrees(angulo_radianos)
    
    return angulo_graus

def calcular_convex_hull(pontos):
    # Certifique-se de que 'pontos' é um numpy array
    pontos = np.array(pontos)

    # Calcular o Convex Hull
    hull = ConvexHull(pontos)
    """
    # Plotar os pontos e o Convex Hull
    plt.plot(pontos[:,0], pontos[:,1], 'o')  # Plotar pontos
    for simplex in hull.simplices:  # Plotar linhas do hull
        plt.plot(pontos[simplex, 0], pontos[simplex, 1], 'k-')
    plt.show()
    """
    
    return hull

def get_caracteristicas_esqueleto(prediction):
    caracteristicas = []

    keypoints = prediction.data.reshape(-1, 3)  # Reshape to (num_keypoints, 3) -> (x, y, confidence)
    keypoint_names = prediction.keypoints

    articulacoes = [[ponto[0], ponto[1]] for ponto in keypoints if ponto[2] > 0]

    convexHull = calcular_convex_hull(articulacoes)
    cHullArea = convexHull.area
    caracteristicas.append(cHullArea)

    for i in range(len(articulacoes) - 1):
        distancia = distancia_entre_articulacoes(articulacoes[i], articulacoes[i + 1])
        angulo = angulo_entre_articulacoes(articulacoes[i], articulacoes[i + 1])

        textoDistancia = f"Distância Entre {keypoint_names[i]} e {keypoint_names[i+1]}: {distancia}"
        textoAngulo = f"Ângulo Entre {keypoint_names[i]} e {keypoint_names[i+1]}: {distancia}"

        caracteristicas.append(distancia)
        print(textoDistancia)
        caracteristicas.append(angulo)
        print(textoAngulo)

    print("-" * 50)
    return caracteristicas

def detectar_pessoas(image_np):
    # Fazer a detecção de objetos com YOLO, filtrando apenas pessoas (classe 0)
    results = model.predict(image_np, classes=[0])
    pessoas_detectadas = results[0]

    return pessoas_detectadas

def detectar_objetos(image_np):
    model_path = "./runs/detect/train10/weights/best.pt"
    model = YOLO(model_path)

    results = model(frame)
    objetos_detectados = results[0]

    return objetos_detectados

def histograma_tons_de_cinza(gray_crop):
    gray_hist = cv2.calcHist([gray_crop], [0], None, [256], [0, 256])
    gray_hist = cv2.normalize(gray_hist, gray_hist).flatten()  # Normalizar e achatar para exibição
    return gray_hist

def direcoes_de_borda(gray_crop):
    # Calcular gradientes usando Sobel
    grad_x = cv2.Sobel(gray_crop, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_crop, cv2.CV_64F, 0, 1, ksize=3)

    # Calcular magnitude e direção do gradiente
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    direcao = np.arctan2(grad_y, grad_x) * (180 / np.pi)  # Converter para graus
    
    # Selecionar pixels que estão na borda (tem pelo menos um vizinho diferente)
    bordas = (gray_crop > 0) & (cv2.morphologyEx(gray_crop, cv2.MORPH_GRADIENT, np.ones((3,3), np.uint8)) > 0)

    # Filtrar direções apenas nos pixels da borda
    return direcao[bordas]

def get_caracteristicas_painel(subimagem):
    caracteristicas = []
    gray_crop = cv2.cvtColor(subimagem, cv2.COLOR_BGR2GRAY)
            
    direcoes_borda = direcoes_de_borda(gray_crop)
    caracteristicas.append(direcoes_borda.tolist())

    histograma = histograma_tons_de_cinza(gray_crop)
    caracteristicas.append(histograma.tolist())

    return caracteristicas

def detectar_faixa(img_rgb, faixa_menor):
    # Converter para HSV para segmentação de cor
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2HSV)

    # Definir intervalo de cor para segmentar a faixa (verde/amarelo)
    lower_green = np.array([30, 40, 40])   # Limite inferior do verde
    upper_green = np.array([90, 255, 255]) # Limite superior do verde

    if (faixa_menor): 
        segmented = cv2.bitwise_and(img_rgb, img_rgb)
    else: 
        mask = cv2.inRange(img_hsv, lower_green, upper_green)
        segmented = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)

    # Converter para escala de cinza e aplicar Canny
    gray = cv2.cvtColor(segmented, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    
    # Aplicar Transformada de Hough para detectar linhas
    linhas = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=80, minLineLength=100, maxLineGap=20)

    linhas_finais = []
    if linhas is not None:
        for linha in linhas:
            x1, y1, x2, y2 = linha[0]
        
            # Calcular ângulo da linha
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

            # Filtrar apenas linhas com ângulo próximo ao da faixa (por exemplo, entre 70° e 110°)
            if faixa_menor and angle < 0 or not faixa_menor and 60 <= angle <= 80:
                linhas_finais.append(linha.tolist())

    return linhas_finais

train_path = os.path.abspath(r'dataset/raw/train') # Caminho para o diretório de vídeos

WINDOW_WIDTH, WINDOW_HEIGHT = 1280, 720
model = YOLO("yolo11s.pt") # Carregar o modelo YOLO pré-treinado
predictor = openpifpaf.Predictor(checkpoint='shufflenetv2k30') # Carregar o modelo OpenPifPaf para detecção de poses
# resnet50, shufflenetv2k30

stop = False
for root, dirs, files in os.walk(train_path):

    if stop: break    
    if root == train_path or "caracteristicas" in root: continue # Não olha os arquivos do diretório raiz

    for index, file in enumerate(files):
        if stop: break
        if not file.endswith(".jpg"): continue
        video_path = os.path.join(root, file)

        capture = cv2.VideoCapture(video_path) # Abrir o vídeo com OpenCV

        if not capture.isOpened(): # Verifica se o vídeo foi aberto corretamente
            raise FileNotFoundError(f"Erro ao abrir o vídeo: {video_path}")

        while capture.isOpened(): # Processar cada frame do vídeo
            ret, frame = capture.read()
            if not ret:
                print("Fim do vídeo ou erro ao ler o frame")
                break

            # Redimensionar o frame
            frame_resized = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))
            image_np = np.array(frame_resized)

            pessoas_detectadas = detectar_pessoas(image_np)

            # Obter coordenadas das detecções de pessoas (bounding boxes)
            boxes = pessoas_detectadas.boxes
            if len(boxes) == 0:
                print("Nenhuma pessoa detectada na cena!")

            caracteristicas_cena = []
            caracteristicas_pessoas = []
            for box in boxes:
                # Extrair as coordenadas da caixa delimitadora
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                subimagem_np = image_np[y1:y2, x1:x2]

                predictions, _, _ = predictor.numpy_image(subimagem_np)

                # Verifique se há predições e imprima a estrutura para depuração
                if len(predictions) == 0:
                    print("Nenhuma articulação detectada no bounding box.")
                
                caracteristicas_box = []
                for prediction in predictions:
                    caracteristicas_pessoas.extend(get_caracteristicas_esqueleto(prediction))
            caracteristicas_cena.append(caracteristicas_pessoas)
            
            image_full_np = np.array(frame)
            objetos_detectados = detectar_objetos(image_full_np)

            boxes = objetos_detectados.boxes  # Contém as coordenadas das caixas delimitadora
            classes = {valor: chave for chave, valor in objetos_detectados.names.items()}

            caracteristicas_painel = [[],[]]
            caracteristicas_faixas = []
            for i, box in enumerate(boxes):
                # Extrair as coordenadas da caixa delimitadora
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                subimagem_np = image_full_np[y1:y2, x1:x2]

                if box.cls == classes["Painel"]: 
                    caracteristicas_painel = get_caracteristicas_painel(subimagem_np)
                elif box.cls == classes["Faixa maior"]:
                    caracteristicas_faixas.extend(detectar_faixa(subimagem_np, faixa_menor=False))
                elif box.cls == classes["Faixa menor"]:
                    caracteristicas_faixas.extend(detectar_faixa(subimagem_np, faixa_menor=True))

            caracteristicas_cena.extend(caracteristicas_painel)
            caracteristicas_cena.append(caracteristicas_faixas)

            with open(video_path.replace(".jpg", ".json").replace("imagens", "caracteristicas"), 'w', encoding='utf-8') as arquivo:
                json.dump(caracteristicas_cena, arquivo, ensure_ascii=False, indent=4)
        


