import os
from PIL import Image, ImageChops, ImageEnhance


def image_to_ela(path, quality=90):
    path = str(path)
    try:
        if path.endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")):
            image = Image.open(path).convert("RGB")

            temp_path = "resaved.jpg"
            image.save(temp_path, "JPEG", quality=quality)
            resaved = Image.open(temp_path)

            ela_image = ImageChops.difference(image, resaved)
            resaved.close()
            os.remove(temp_path)

            band_values = ela_image.getextrema()
            max_value = max([val[1] for val in band_values])

            if max_value == 0:
                max_value = 1

            scale = 255.0 / max_value
            ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)

            return ela_image
    except Exception as e:
        print(f"Could not convert {path} to ELA: {str(e)}")
        return None