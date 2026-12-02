"""
Wspólny preprocessing obrazów dla treningu (train_pokemon.py), EDA (eda_pokemon.py)
i dashboardu (dashboard.py). Moduł nie importuje torcha, więc EDA działa bez PyTorcha.
"""
from PIL import Image
TARGET_SIZE = (224, 224)
BG_COLOR = (255, 255, 255)
def letterbox_image(img, target_size=TARGET_SIZE, bg_color=BG_COLOR):
    """
    Obsługuje kanał alfa (wklejenie na białe tło) oraz wykonuje
    proporcjonalny letterboxing do wymiarów 224x224 bez deformacji sylwetki.
    """
    if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
        img = img.convert('RGBA')
        bg = Image.new('RGBA', img.size, (*bg_color, 255))
        img = Image.alpha_composite(bg, img).convert('RGB')
    else:
        img = img.convert('RGB')
    w, h = img.size
    scale = min(target_size[0] / w, target_size[1] / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', target_size, bg_color)
    pad_x = (target_size[0] - new_w) // 2
    pad_y = (target_size[1] - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas