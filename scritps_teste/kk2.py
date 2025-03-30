import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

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

        class_id = next((chave for chave, valor in class_names.items() if valor == "Máquina"), None)
        # Filtrar as detecções para a classe "Painel"
        for i, box in enumerate(boxes):
            if box.cls != class_id: continue
            # Pegue a quinta caixa delimitadora (objeto 5, índice 4)
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()  # Mover para a CPU e converter para NumPy

            # Realizar o crop no objeto 5
            cropped_object = frame[int(y1):int(y2), int(x1):int(x2)]

            ########
            # Converter o crop para escala de cinza
            gray_crop = cv2.cvtColor(cropped_object, cv2.COLOR_BGR2GRAY)
            
            # Calcular gradientes usando Sobel
            grad_x = cv2.Sobel(gray_crop, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray_crop, cv2.CV_64F, 0, 1, ksize=3)

            # Calcular magnitude e direção do gradiente
            magnitude = np.sqrt(grad_x**2 + grad_y**2)
            direcao = np.arctan2(grad_y, grad_x) * (180 / np.pi)  # Converter para graus
            
            # Selecionar pixels que estão na borda (tem pelo menos um vizinho diferente)
            bordas = (gray_crop > 0) & (cv2.morphologyEx(gray_crop, cv2.MORPH_GRADIENT, np.ones((3,3), np.uint8)) > 0)

            # Filtrar direções apenas nos pixels da borda
            direcoes_borda = direcao[bordas]
            ######## Direções Borda
            ########
            # Calcular o histograma de tons de cinza
            gray_hist = cv2.calcHist([gray_crop], [0], None, [256], [0, 256])
            gray_hist = cv2.normalize(gray_hist, gray_hist).flatten()  # Normalizar e achatar para exibição
            ######## Histograma

            # Criar figura com subplots para exibir os resultados
            fig, axs = plt.subplots(1, 3, figsize=(15, 5))

            # Exibir imagem original (crop) em escala de cinza
            axs[0].imshow(gray_crop, cmap='gray')
            axs[0].set_title("Imagem em Escala de Cinza do Crop")
            axs[0].axis("off")

            # Exibir histograma das direções dos gradientes
            axs[1].hist(direcoes_borda, bins=30, range=(0, 180), edgecolor='black')
            axs[1].set_xlabel("Direção do Gradiente (graus)")
            axs[1].set_ylabel("Frequência")
            axs[1].set_title("Histograma das Direções do Gradiente na Borda")

            # Exibir histograma de tons de cinza
            axs[2].plot(range(256), gray_hist, color='gray')
            axs[2].set_xlabel("Intensidade do Tom de Cinza")
            axs[2].set_ylabel("Frequência")
            axs[2].set_title("Histograma de Tons de Cinza")

            plt.tight_layout()
            plt.show()

        # Exibir o frame original com as detecções (opcional)
        frame_with_boxes = result.plot()  # Gera o frame com as caixas delimitadoras
        # cv2.imshow("Detecção de Objetos", frame_with_boxes)

        # Quebra o loop se pressionar 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Liberar o vídeo e fechar as janelas
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
