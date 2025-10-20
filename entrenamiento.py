#!/usr/bin/env python3
"""
Script de entrenamiento YOLO para detección de chalecos de seguridad
Entrena un modelo YOLO usando solo el 10% de las imágenes de train, valid y test
para detectar si una persona lleva chaleco de seguridad o no
"""

import os
import shutil
import random
import yaml
from pathlib import Path
from ultralytics import YOLO
import torch

def crear_dataset_reducido(porcentaje=0.1):
    """
    Crea un dataset reducido con el porcentaje especificado de cada carpeta
    """
    print(f"Creando dataset reducido con {porcentaje*100}% de los datos...")
    
    # Crear estructura de carpetas para el dataset reducido
    dataset_reducido = Path(__file__).parent / "dataset_reducido"
    dataset_reducido.mkdir(parents=True, exist_ok=True)

    
    for split in ['train', 'valid', 'test']:
        (dataset_reducido / split / 'images').mkdir(parents=True, exist_ok=True)
        (dataset_reducido / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Procesar cada split
    for split in ['train', 'valid', 'test']:
        print(f"\nProcesando {split}...")
        
        # Obtener lista de imágenes
        images_dir = Path(f"dataset/{split}/images")
        labels_dir = Path(f"dataset/{split}/labels")
        
        if not images_dir.exists():
            print(f"Advertencia: No se encontró la carpeta {images_dir}")
            continue
            
        # Obtener todas las imágenes
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpeg"))
        total_images = len(image_files)
        num_seleccionadas = max(1, int(total_images * porcentaje))
        
        print(f"  Total de imágenes: {total_images}")
        print(f"  Seleccionando: {num_seleccionadas}")
        
        # Seleccionar imágenes aleatoriamente
        random.seed(42)  # Para reproducibilidad
        imagenes_seleccionadas = random.sample(image_files, num_seleccionadas)
        
        # Copiar imágenes y etiquetas seleccionadas
        for img_path in imagenes_seleccionadas:
            try:
                # Crear carpeta destino completa si no existe
                dst_img = (dataset_reducido / split / 'images' / img_path.name).resolve()
                dst_img.parent.mkdir(parents=True, exist_ok=True)

                # Copiar imagen (convertir a string para evitar errores de Path largos)
                shutil.copy2(str(img_path.resolve()), str(dst_img))

                # Copiar etiqueta correspondiente
                label_name = img_path.stem + '.txt'
                src_label = (labels_dir / label_name).resolve()
                if src_label.exists():
                    dst_label = (dataset_reducido / split / 'labels' / label_name).resolve()
                    dst_label.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(src_label), str(dst_label))
                else:
                    print(f"  Advertencia: No se encontró la etiqueta {src_label}")

            except Exception as e:
                print(f"⚠️ Error copiando {img_path.name}: {e}")

    print(f"\nDataset reducido creado en: {dataset_reducido}")
    return dataset_reducido

def crear_config_yaml(dataset_path):
    """
    Crea el archivo data.yaml para el entrenamiento
    """
    config = {
        'path': str(dataset_path.absolute()),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 2,  # Número de clases
        'names': ['sin_chaleco', 'con_chaleco']  # Nombres de las clases
    }
    
    yaml_path = dataset_path / 'data.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Archivo de configuración creado: {yaml_path}")
    return yaml_path

def entrenar_modelo(config_path, epochs=25, imgsz=416):
    """
    Entrena el modelo YOLO con configuración optimizada para velocidad
    """
    print(f"\nIniciando entrenamiento optimizado...")
    print(f"Épocas: {epochs} (reducidas para entrenamiento más rápido)")
    print(f"Tamaño de imagen: {imgsz} (reducido para mayor velocidad)")
    
    # Cargar modelo pre-entrenado
    model = YOLO('yolov8n.pt')  # Modelo nano para entrenamiento rápido
    
    # Entrenar el modelo con configuración optimizada
    results = model.train(
        data=str(config_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=32,  # Batch size aumentado para mejor utilización de GPU
        device='cuda' if torch.cuda.is_available() else 'cpu',
        project='modelo_entrenado',
        name='chaleco_detection',
        exist_ok=True,
        save=True,
        save_period=5,  # Guardar cada 5 épocas
        val=True,
        plots=True,
        verbose=True,
        patience=10,  # Early stopping si no mejora
        lr0=0.01,  # Learning rate inicial
        weight_decay=0.0005,  # Weight decay para regularización
        warmup_epochs=3,  # Warmup epochs
        cos_lr=True,  # Cosine learning rate scheduler
        close_mosaic=10  # Cerrar mosaic augmentation en las últimas épocas
    )
    
    return results

def main():
    """
    Función principal
    """
    print("=== ENTRENAMIENTO YOLO PARA DETECCIÓN DE CHALECOS DE SEGURIDAD ===")
    print("Este script entrenará un modelo YOLO para detectar chalecos de seguridad")
    print("usando solo el 10% de los datos de cada carpeta (train, valid, test)\n")
    
    # Verificar que existe el dataset original
    if not Path("dataset").exists():
        print("Error: No se encontró la carpeta 'dataset'")
        return
    
    # Verificar que existe el modelo pre-entrenado
    if not Path("yolov8n.pt").exists():
        print("Error: No se encontró el archivo 'yolov8n.pt'")
        print("Descargando modelo pre-entrenado...")
        model = YOLO('yolov8n.pt')
        print("Modelo descargado correctamente")
    
    try:
        # 1. Crear dataset reducido (10% de cada carpeta)
        dataset_reducido = crear_dataset_reducido(porcentaje=0.1)
        
        # 2. Crear archivo de configuración
        config_path = crear_config_yaml(dataset_reducido)
        
        # 3. Entrenar modelo
        print(f"\n{'='*50}")
        print("INICIANDO ENTRENAMIENTO")
        print(f"{'='*50}")
        
        results = entrenar_modelo(
            config_path=config_path,
            epochs=25,  # Reducido de 50 a 25 épocas
            imgsz=416   # Reducido de 640 a 416 para mayor velocidad
        )
        
        print(f"\n{'='*50}")
        print("ENTRENAMIENTO COMPLETADO")
        print(f"{'='*50}")
        print(f"Resultados guardados en: modelo_entrenado/chaleco_detection/")
        print(f"Mejor modelo: modelo_entrenado/chaleco_detection/weights/best.pt")
        print(f"Último modelo: modelo_entrenado/chaleco_detection/weights/last.pt")
        
        # Mostrar métricas finales
        if hasattr(results, 'results_dict'):
            print(f"\nMétricas finales:")
            for key, value in results.results_dict.items():
                if isinstance(value, (int, float)):
                    print(f"  {key}: {value:.4f}")
        
    except Exception as e:
        print(f"Error durante el entrenamiento: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
