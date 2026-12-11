import io
from PIL import Image, ImageChops

def image_to_ela(path, quality=90, scale=None):
    image = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    ela = ImageChops.difference(image, Image.open(buf))
    
    if scale is not None:
        ela = ela.point(lambda v: min(255, v * scale))

    return ela