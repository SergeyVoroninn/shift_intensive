import os
import sys
import random
import shutil

if __name__ == '__main__':
    train_image_path = r'E:\shift_intensive\shift-intensive-detector\data\train\images'
    train_labels_path = r'E:\shift_intensive\shift-intensive-detector\data\train\labels'
    
    val_image_path = r'E:\shift_intensive\shift-intensive-detector\data\val\images'
    val_labels_path = r'E:\shift_intensive\shift-intensive-detector\data\val\labels'

    train_images = os.listdir(train_image_path)

    num_to_transfer = len(train_images) // 5 # Берём 20% изображений 
    imgs_to_transfer = random.sample(train_images, num_to_transfer)

    # Переносим картинки
    for img in imgs_to_transfer:
        # os.path.join красиво и безопасно соединяет пути без ручных слэшей
        src_img = os.path.join(train_image_path, img)
        dst_img = os.path.join(val_image_path, img)
        
        try:
            shutil.move(src_img, dst_img)
        except Exception as e:
            print(f'file {img} error: {e}')

    # Переносим файлы разметки (.txt)
    for img in imgs_to_transfer:
        txt = img.replace('.jpg', '.txt') # Безопаснее менять с точкой
        
        src_txt = os.path.join(train_labels_path, txt)
        dst_txt = os.path.join(val_labels_path, txt)
        
        try:
            shutil.move(src_txt, dst_txt)
        except Exception as e:
            # ИСПРАВЛЕНО: теперь выводится правильное имя файла в случае ошибки
            print(f'file {txt} error: {e}')
            
    print(f"Успешно перенесено объектов: {len(imgs_to_transfer)}")
