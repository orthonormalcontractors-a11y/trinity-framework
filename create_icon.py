#!/usr/bin/env python3
"""
Create Trinity Framework icon in multiple formats.
"""

from PIL import Image, ImageDraw
import os

def create_trinity_icon(size=256, output_dir="."):
    """Create Trinity icon."""
    # Create image with transparency
    img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    
    center_x, center_y = size // 2, size // 2
    radius = size // 3
    
    # Element 1: Sequence (blue) - top
    draw.ellipse(
        [center_x - radius, center_y - radius - size//8,
         center_x + radius, center_y + radius - size//8],
        fill=(52, 152, 219, 255), outline=(41, 128, 185, 255), width=max(2, size//32)
    )
    
    # Element 2: Structure (green) - bottom left
    draw.ellipse(
        [center_x - radius - size//6, center_y - radius + size//12,
         center_x + radius - size//6, center_y + radius + size//12],
        fill=(46, 204, 113, 255), outline=(39, 174, 96, 255), width=max(2, size//32)
    )
    
    # Element 3: Intervention (red/orange) - bottom right
    draw.ellipse(
        [center_x - radius + size//6, center_y - radius + size//12,
         center_x + radius + size//6, center_y + radius + size//12],
        fill=(231, 76, 60, 255), outline=(192, 57, 43, 255), width=max(2, size//32)
    )
    
    # Draw connections (lines)
    line_width = max(2, size//32)
    draw.line(
        [center_x, center_y - size//8, center_x - size//6, center_y + size//12],
        fill=(149, 165, 166, 200), width=line_width
    )
    draw.line(
        [center_x, center_y - size//8, center_x + size//6, center_y + size//12],
        fill=(149, 165, 166, 200), width=line_width
    )
    draw.line(
        [center_x - size//6, center_y + size//12, center_x + size//6, center_y + size//12],
        fill=(149, 165, 166, 200), width=line_width
    )
    
    # Add "T" symbol in center
    font_size = size // 4
    try:
        # Try to use a nice font
        from PIL import ImageFont
        # Use default font
        font = ImageFont.load_default()
    except:
        font = None
    
    text = "T"
    bbox = draw.textbbox((0, 0), text, font=font) if font else (0, 0, 20, 20)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    text_x = center_x - text_width // 2
    text_y = center_y - text_height // 2 - size//8
    
    draw.text(
        (text_x, text_y), text,
        fill=(255, 255, 255, 255), font=font
    )
    
    # Save in multiple formats
    png_path = os.path.join(output_dir, "trinity_icon.png")
    ico_path = os.path.join(output_dir, "trinity_icon.ico")
    
    img.save(png_path, "PNG")
    
    # Create ICO file (for Windows)
    ico_sizes = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    ico_images = []
    for ico_size in ico_sizes:
        resized = img.resize(ico_size, Image.Resampling.LANCZOS)
        ico_images.append(resized)
    
    img.save(ico_path, "ICO", sizes=[(s[0], s[1]) for s in ico_sizes])
    
    print(f"Created icon: {png_path}")
    print(f"Created icon: {ico_path}")
    
    return img

if __name__ == "__main__":
    create_trinity_icon(size=256)
    create_trinity_icon(size=64)  # Also create smaller version
    print("Icons created successfully!")

