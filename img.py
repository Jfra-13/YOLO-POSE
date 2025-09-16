# Importamos la clase YOLO desde la librería Ultralytics
from ultralytics import YOLO
import os

# Verificamos si existe el archivo de imagen
image_path = os.path.join("recursos", "supermercado.jpg")  # Forma más segura de construir rutas
# image_path = "recursos/bus.jpg"  # También puedes usar esta forma con barras normales

# Verificar si el archivo existe antes de proceder
if not os.path.exists(image_path):
    print(f"Error: No se encuentra el archivo {image_path}")
    print("Por favor, verifica que:")
    print("1. Existe la carpeta 'recursos' en el directorio actual")
    print("2. El archivo 'bus.jpg' está dentro de la carpeta 'recursos'")
    print(f"Directorio actual: {os.getcwd()}")
    exit()

# Cargamos el modelo YOLO preentrenado para estimación de pose (versión ligera 'nano')
print("Cargando modelo YOLO...")
model = YOLO("yolo11n-pose.pt")

# Realizamos la predicción con tracking
print(f"Procesando imagen: {image_path}")
try:
    result = model.track(source=image_path, show=True, save=True)
    print("¡Procesamiento completado exitosamente!")
    print("Al final de la ejecución se creará una carpeta 'runs' con los resultados")
    
except Exception as e:
    print(f"Error durante el procesamiento: {e}")

# Opcional: También puedes procesar la imagen sin tracking, solo detección
# result = model.predict(source=image_path, show=True, save=True)