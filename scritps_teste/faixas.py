import cv2
import numpy as np
import os
from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2
import numpy as np

def detectar_faixa(img_rgb, faixa_menor):
    """
    Detecta e desenha apenas as linhas da faixa de segurança na imagem, 
    ignorando outras linhas indesejadas, como janelas e objetos.
    
    Parâmetros:
    - img_rgb: imagem original em formato RGB.

    Retorna:
    - Imagem com as linhas da faixa destacadas.
    """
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

    # Criar cópia da imagem original para desenhar as linhas detectadass
    img_plot = img_rgb.copy()

    linhas_finais = []
    if linhas is not None:
        for linha in linhas:
            x1, y1, x2, y2 = linha[0]
        
            # Calcular ângulo da linha
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

            # Filtrar apenas linhas com ângulo próximo ao da faixa (por exemplo, entre 70° e 110°)
            if faixa_menor and angle < 0 or not faixa_menor and 60 <= angle <= 80:
                linhas_finais.append(linha)
                cv2.line(img_plot, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Verde

    """
    caracteristica = np.array(linhas_finais)
    caracteristica = np.swapaxes(caracteristica, 1, 2)
    
    if caracteristica.shape[0] < 60:
        pad_x = 60 - caracteristica.shape[0]
        caracteristica = np.pad(caracteristica, ((0, pad_x), (0, 0), (0, 0)), mode='constant')
    
    if caracteristica.shape[1] < 60:
        pad_y = 60 - caracteristica.shape[1]
        caracteristica = np.pad(caracteristica, ((0, 0), (0, pad_y), (0, 0)), mode='constant')
    """

    return img_plot


def main():
    # Carregar o modelo pré-treinado
    model_path = "./runs/detect/train10/weights/best.pt"
    model = YOLO(model_path)

    # Abrir o vídeo
    video_path = "scritps_teste/1_tr1.mp4"
    cap = cv2.VideoCapture(video_path)

    # Verificar se o vídeo foi carregado corretamente
    if not cap.isOpened():
        print("Erro ao carregar o vídeo")
        return

    frame_count = 0
    while True:
        # Captura frame por frame
        ret, frame = cap.read()

        if not ret:
            print("Fim do vídeo")
            break

        # Realizar a detecção no frame
        results = model(frame)

        # 'results' é uma lista de objetos de detecção, precisamos acessar o primeiro item (que é o resultado da detecção no frame)
        result = results[0]

        # Obter as coordenadas da caixa delimitadora dos objetos detectados
        boxes = result.boxes  # Contém as coordenadas das caixas delimitadoras
        class_names = result.names  # Contém os nomes das classes

        class_id = next((chave for chave, valor in class_names.items() if valor == "Faixa maior"), None)
        # Filtrar as detecções para a classe "Painel"
        for i, box in enumerate(boxes):
            if box.cls != class_id: continue
            # Pegue a quinta caixa delimitadora (objeto 5, índice 4)
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()  # Mover para a CPU e converter para NumPy

            # Realizar o crop no objeto 5
            cropped_object = frame[int(y1):int(y2), int(x1):int(x2)]

            # Subdiretório onde os frames serão salvos
            subdir = 'frames_salvos'

            nome_arquivo = f'frame_{frame_count:04d}.jpg'   

            # Cria o subdiretório, se não existir
            os.makedirs(subdir, exist_ok=True)

            img_plot = detectar_faixa(cropped_object, False)

            # Mostra o frame
            cv2.imshow('Frame Linhas', img_plot)

            # Caminho completo do arquivo
            caminho_completo = os.path.join(subdir, nome_arquivo)   

            # Salva o frame
            cv2.imwrite(caminho_completo, img_plot)
            
            # Quebra o loop se pressionar 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_count += 1

    # Libera recursos
    cap.release()
    cv2.destroyAllWindows()


main()