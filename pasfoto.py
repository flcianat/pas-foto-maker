import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter
from rembg import remove
import cv2
import numpy as np
from io import BytesIO
from streamlit_cropper import st_cropper

st.set_page_config(
    page_title="AI Foto Formal",
    layout="centered"
)

st.title("📸 AI Foto Formal Generator")

st.write(
    "Upload foto diri, atur zoom & crop, lalu sistem akan mengubahnya menjadi foto formal."
)

# =========================
# SIDEBAR
# =========================

st.sidebar.title("⚙ Pengaturan")

bg_option = st.sidebar.selectbox(
    "Background",
    ["Merah", "Biru", "Putih", "Abu-abu"]
)

size_option = st.sidebar.selectbox(
    "Ukuran Foto",
    [
        "2x3 - Ijazah",
        "3x4 - Lamaran",
        "4x6 - Dokumen",
        "Portrait Formal"
    ]
)

brightness = st.sidebar.slider("Brightness", 0.8, 1.5, 1.08, 0.01)
contrast = st.sidebar.slider("Contrast", 0.8, 1.5, 1.12, 0.01)
sharpness = st.sidebar.slider("Sharpness", 0.8, 2.0, 1.2, 0.01)

# =========================
# DATA
# =========================

bg_colors = {
    "Merah": (220, 20, 20),
    "Biru": (0, 102, 255),
    "Putih": (255, 255, 255),
    "Abu-abu": (230, 230, 230)
}

sizes = {
    "2x3 - Ijazah": (236, 354),
    "3x4 - Lamaran": (354, 472),
    "4x6 - Dokumen": (472, 709),
    "Portrait Formal": (600, 800)
}


def convert_image_to_bytes(image):
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


# =========================
# UPLOAD
# =========================

uploaded_file = st.file_uploader(
    "Upload Foto Diri",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGBA")

    st.subheader("✂ Atur Zoom & Crop")

    cropped_image = st_cropper(
        image,
        realtime_update=True,
        box_color="#0000FF",
        aspect_ratio=(3, 4)
    )

    if st.button("✨ Generate Foto Formal"):
        with st.spinner("🤖 Sedang memproses foto..."):

            # REMOVE BG
            removed_bg = remove(cropped_image)

            person = np.array(removed_bg)
            rgb = person[:, :, :3]

            # FACE DETECTION
            cv_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades +
                "haarcascade_frontalface_default.xml"
            )

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(80, 80)
            )

            if len(faces) > 0:
                faces = sorted(
                    faces,
                    key=lambda x: x[2] * x[3],
                    reverse=True
                )

                x, y, fw, fh = faces[0]

                top = max(y - int(fh * 0.5), 0)
                bottom = min(y + int(fh * 2.8), person.shape[0])

                left = max(x - int(fw * 0.8), 0)
                right = min(
                    x + fw + int(fw * 0.8),
                    person.shape[1]
                )

                cropped = person[top:bottom, left:right]
            else:
                cropped = person

            portrait = Image.fromarray(cropped)

            # ENHANCE
            portrait = ImageEnhance.Brightness(
                portrait
            ).enhance(brightness)

            portrait = ImageEnhance.Contrast(
                portrait
            ).enhance(contrast)

            portrait = ImageEnhance.Sharpness(
                portrait
            ).enhance(sharpness)

            portrait = portrait.filter(
                ImageFilter.SHARPEN
            )

            # BACKGROUND
            bg_color = bg_colors[bg_option]

            bg_width = 900
            bg_height = 1200

            background = Image.new(
                "RGBA",
                (bg_width, bg_height),
                bg_color + (255,)
            )

            aspect_ratio = portrait.width / portrait.height

            new_height = int(bg_height * 0.92)
            new_width = int(new_height * aspect_ratio)

            portrait = portrait.resize(
                (new_width, new_height)
            )

            x_pos = (bg_width - portrait.width) // 2
            y_pos = bg_height - portrait.height

            background.paste(
                portrait,
                (x_pos, y_pos),
                portrait
            )

            # FINAL SIZE
            width, height = sizes[size_option]

            canvas = Image.new(
                "RGBA",
                (width, height),
                bg_color + (255,)
            )

            bg_aspect = background.width / background.height
            target_aspect = width / height

            if bg_aspect > target_aspect:
                new_h = height
                new_w = int(height * bg_aspect)
            else:
                new_w = width
                new_h = int(width / bg_aspect)

            resized_bg = background.resize(
                (new_w, new_h)
            )

            paste_x = (width - new_w) // 2
            paste_y = (height - new_h) // 2

            canvas.paste(
                resized_bg,
                (paste_x, paste_y)
            )

            final_image = canvas

        # PREVIEW
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📷 Foto Crop")
            st.image(cropped_image, use_container_width=True)

        with col2:
            st.subheader("✨ Foto Formal")
            st.image(final_image, use_container_width=True)

        st.download_button(
            "⬇ Download Foto Formal",
            data=convert_image_to_bytes(final_image),
            file_name="foto_formal.png",
            mime="image/png"
        )

        st.success("✅ Foto formal berhasil dibuat!")
