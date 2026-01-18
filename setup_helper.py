import os
import sys

def patch_basicsr():
    """
    Находит файл degradations.py в установленной библиотеке
    и меняет 'functional_tensor' на 'functional'.
    """
    print("--- ПРИМЕНЕНИЕ ПАТЧА BASICSR ---")
    try:
        import basicsr
        pkg_path = os.path.dirname(basicsr.__file__)
        target_file = os.path.join(pkg_path, 'data', 'degradations.py')
        
        if not os.path.exists(target_file):
            print(f"[SKIP] Файл не найден: {target_file}")
            return

        with open(target_file, 'r', encoding='utf-8') as f:
            content = f.read()

        old_str = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
        new_str = "from torchvision.transforms.functional import rgb_to_grayscale"

        if old_str in content:
            new_content = content.replace(old_str, new_str)
            with open(target_file, 'w', encoding='utf-8') as f:
                f.write(new_content)
            print("[SUCCESS] Ошибка в библиотеке BasicSR успешно исправлена!")
        elif new_str in content:
            print("[OK] Библиотека уже исправлена ранее.")
        else:
            print("[WARNING] Не нашел строку для замены. Возможно, версия библиотеки изменилась.")

    except ImportError:
        print("[ERROR] BasicSR не установлен!")
    except Exception as e:
        print(f"[ERROR] Ошибка при патче: {e}")

def check_cuda():
    """Проверяет работу видеокарты"""
    print("\n--- ПРОВЕРКА GPU ---")
    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"[SUCCESS] CUDA активна! Используется: {gpu_name}")
        else:
            print("[WARNING] CUDA НЕ найдена. Будет использоваться медленный CPU.")
    except Exception as e:
        print(f"[ERROR] Не удалось проверить PyTorch: {e}")

if __name__ == "__main__":
    patch_basicsr()
    check_cuda()