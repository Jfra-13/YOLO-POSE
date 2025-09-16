from ultralytics import YOLO
import cv2
import os

# Cargar modelo YOLO
model = YOLO("yolo11n-pose.pt")

# Ruta del video de entrada (adaptada para Windows)
video_path = os.path.join("recursos", "video-prueba-01.mp4")
# video_path = "recursos/video-prueba-02.mp4"  # Alternativa con barras normales

# Verificar si el archivo existe
if not os.path.exists(video_path):
    print(f"Error: No se encuentra el archivo {video_path}")
    print("Por favor, coloca el video en la carpeta 'recursos'")
    print(f"Directorio actual: {os.getcwd()}")
    exit()

# Abrir video de entrada
cap = cv2.VideoCapture(video_path)

# Verificar si el video se abrió correctamente
if not cap.isOpened():
    print("Error: No se puede abrir el video")
    exit()

# Obtener propiedades del video
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Video cargado: {video_path}")
print(f"Resolución: {width}x{height}")
print(f"FPS: {fps}")

# Configurar writer para MP4
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
output_path = 'output_pose_tracking.mp4'
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# Procesar video frame por frame
frame_count = 0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    print(f"Procesando frame {frame_count}/{total_frames}", end='\r')

    # Realizar tracking
    results = model.track(frame, persist=True)

    # Anotar el frame
    annotated_frame = results[0].plot()

    # Escribir frame al video de salida
    out.write(annotated_frame)

# Limpiar recursos
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"\n¡Video guardado como: {output_path}!")