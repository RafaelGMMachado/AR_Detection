import cv2
import numpy as np
import os
from ultralytics import YOLO

import cv2
import numpy as np

def plot_Hough_Lines(linhas, img_rgb, xi=0, yi=0):
    """
    Desenha as N maiores linhas detectadas pela Transformada de Hough em uma imagem RGB.
    
    Parâmetros:
    - linhas: array de linhas detectadas pela Transformada de Hough.
    - img_rgb: imagem original em formato RGB.
    - xi, yi: deslocamento opcional das coordenadas (padrão é 0).

    Retorna:
    - Imagem com as N maiores linhas desenhadas.
    """
    
    # Criar uma cópia da imagem original
    img_plot = img_rgb.copy()

    # Lista para armazenar as linhas e seus comprimentos
    linhas_comprimentos = []

    if linhas is not None:
        # Calcula o comprimento de cada linha detectada
        for linha in linhas:
            x1, y1, x2, y2 = linha[0]

            # Calcular ângulo da linha
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

            # Filtrar apenas linhas com ângulo próximo ao da faixa (por exemplo, entre 70° e 110°)
            if 70 <= abs(angle) <= 80:
                cv2.line(img_plot, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Verde
        """
            comprimento = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            linhas_comprimentos.append(((x1, y1, x2, y2), comprimento))

        # Ordena as linhas do maior para o menor comprimento
        linhas_ordenadas = sorted(linhas_comprimentos, key=lambda x: x[1], reverse=True)

        # Seleciona as 10 maiores linhas
        N = min(5, len(linhas_ordenadas))  # Evita erro se houver menos de 10 linhas
        maiores_linhas = linhas_ordenadas[:N]

        # Desenha as linhas na imagem copiada
        for (x1, y1, x2, y2), _ in maiores_linhas:
            cv2.line(img_plot, (x1 + xi, y1 + yi), (x2 + xi, y2 + yi), (0, 255, 0), 2)  # Verde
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

            # Converter rgb to gray
            img_gray = cv2.cvtColor(cropped_object, cv2.COLOR_BGR2GRAY)

            img_gray = cv2.GaussianBlur(img_gray, (5, 5), 0)

            # Aplica o detector de bordas de Canny
            edges = cv2.Canny(img_gray, threshold1=50, threshold2=150)

            linhas = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10)

            img_plot = plot_Hough_Lines(linhas, cropped_object,0,0)

            # Mostra o frame
            cv2.imshow('Frame Hough', edges)    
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