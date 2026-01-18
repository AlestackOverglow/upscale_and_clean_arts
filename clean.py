import os
import sys
import glob
import cv2
import torch
import requests
import numpy as np
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

# --- ЗАПЛАТКА ДЛЯ ОШИБКИ IMPORT ---
import torchvision.transforms.functional as F
sys.modules['torchvision.transforms.functional_tensor'] = F
# ----------------------------------

def imread_unicode(path):
    """Читает изображение, даже если в пути есть русские буквы"""
    try:
        stream = open(path, "rb")
        bytes = bytearray(stream.read())
        numpyarray = np.asarray(bytes, dtype=np.uint8)
        img = cv2.imdecode(numpyarray, cv2.IMREAD_UNCHANGED)
        return img
    except Exception as e:
        return None

def imwrite_unicode(path, img):
    """Сохраняет изображение, даже если в пути есть русские буквы"""
    try:
        is_success, im_buf = cv2.imencode(".png", img)
        if is_success:
            im_buf.tofile(path)
            return True
    except Exception as e:
        return False
    return False

def download_model(url, save_path):
    if not os.path.exists(save_path):
        print(f"Скачиваю модель: {save_path}...")
        response = requests.get(url, stream=True)
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Скачивание завершено!")
    return save_path

def main():
    # Папки
    input_folder = 'inputs'
    output_folder = 'results'
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(input_folder, exist_ok=True)

    # Модель
    model_url = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth'
    model_path = 'RealESRGAN_x4plus_anime_6B.pth'
    download_model(model_url, model_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Устройство: {device}")
    
    # Настройка модели
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
    
    upsampler = RealESRGANer(
        scale=4,
        model_path=model_path,
        model=model,
        tile=400,    # Если вылетает ошибка Memory, ставьте 200
        tile_pad=10,
        pre_pad=0,
        half=False,  # <--- ВАЖНО! Выключили fp16, чтобы не было черных картинок
        gpu_id=0 if device.type == 'cuda' else None
    )

    # Поиск файлов
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(input_folder, ext)))

    print(f"Найдено изображений: {len(files)}")

    for idx, path in enumerate(files):
        img_name = os.path.basename(path)
        print(f"[{idx+1}/{len(files)}] Обработка: {img_name}")
        
        try:
            # Используем нашу функцию для чтения (русские пути)
            img = imread_unicode(path)
            
            if img is None:
                print(f"  Ошибка: не могу прочитать {img_name}")
                continue

            # Обработка
            # outscale=4 увеличивает в 4 раза. Можно поставить outscale=2
            output, _ = upsampler.enhance(img, outscale=4)

            # Сохранение (русские пути)
            save_path = os.path.join(output_folder, os.path.splitext(img_name)[0] + '_clean.png')
            success = imwrite_unicode(save_path, output)
            
            if not success:
                print("  Ошибка сохранения!")
            
        except Exception as e:
            print(f"  Критическая ошибка с {img_name}: {e}")

    print("\nВсе готово!")

if __name__ == "__main__":
    main()