# Importamos la clase YOLO desde la librería Ultralytics
from ultralytics import YOLO
import os

# Verificamos si existe el archivo de imagen
image_path = os.path.join("recursos", "supermercado.jpg")  # Forma más segura de construir rutas

# Verificar si el archivo existe antes de proceder
if not os.path.exists(image_path):
    print(f"Error: No se encuentra el archivo {image_path}")
    print("Verificar que:")
    print("1. Existe la carpeta 'recursos' en el directorio actual")
    print("2. El archivo 'bus.jpg' está dentro de la carpeta 'recursos'")
    print(f"Directorio actual: {os.getcwd()}")
    exit()

# Cargamos el modelo YOLO preentrenado para estimación de pose (versión ligera 'nano')
model = YOLO("yolo11n-pose.pt")

# Realizamos la predicción con tracking
print(f"Procesando imagen: {image_path}")
try:
    result = model.track(source=image_path, show=True, save=True)
    print("¡Procesamiento completado exitosamente!")
    print("Se creará una carpeta 'runs' con los resultados")
    
except Exception as e:
    print(f"Error durante el procesamiento: {e}")

# Opcional: También puedes procesar la imagen sin tracking, solo detección
# result = model.predict(source=image_path, show=True, save=True)