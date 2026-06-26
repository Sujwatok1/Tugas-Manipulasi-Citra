import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Fungsi Histogram
# ==========================================
def show_histogram(img, title):
    plt.figure(figsize=(6,4))
    plt.hist(img.ravel(), bins=256, range=[0,256], color='black')
    plt.title(title)
    plt.xlabel("Nilai Pixel")
    plt.ylabel("Frekuensi")
    plt.show()


# ==========================================
# Bagian A : Membaca Citra
# ==========================================
img1 = cv.imread("image1.jpg")
img2 = cv.imread("image2.jpg")

img1_rgb = cv.cvtColor(img1, cv.COLOR_BGR2RGB)
img2_rgb = cv.cvtColor(img2, cv.COLOR_BGR2RGB)

print("===== IMAGE 1 =====")
print("Shape :", img1.shape)
print("Tipe data :", img1.dtype)
print("Pixel minimum :", np.min(img1))
print("Pixel maksimum :", np.max(img1))

print("\n===== IMAGE 2 =====")
print("Shape :", img2.shape)
print("Tipe data :", img2.dtype)
print("Pixel minimum :", np.min(img2))
print("Pixel maksimum :", np.max(img2))

plt.figure(figsize=(12,5))

plt.subplot(2,2,1)
plt.imshow(img1)
plt.title("Image1 sebelum konversi")

plt.subplot(2,2,2)
plt.imshow(img1_rgb)
plt.title("Image1 sesudah RGB")

plt.subplot(2,2,3)
plt.imshow(img2)
plt.title("Image2 sebelum konversi")

plt.subplot(2,2,4)
plt.imshow(img2_rgb)
plt.title("Image2 sesudah RGB")

plt.show()


# ==========================================
# Bagian B : Resize
# ==========================================
ukuran = (600,400)

img1_resize = cv.resize(img1_rgb, ukuran)
img2_resize = cv.resize(img2_rgb, ukuran)

print("\nUkuran image1 sebelum resize :", img1_rgb.shape)
print("Ukuran image1 sesudah resize :", img1_resize.shape)

print("\nUkuran image2 sebelum resize :", img2_rgb.shape)
print("Ukuran image2 sesudah resize :", img2_resize.shape)

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(img1_resize)
plt.title("Image1 Resize")

plt.subplot(1,2,2)
plt.imshow(img2_resize)
plt.title("Image2 Resize")

plt.show()


# ==========================================
# Bagian C : Image Blending
# ==========================================
blend1 = cv.addWeighted(img1_resize,0.2,img2_resize,0.8,0)
blend2 = cv.addWeighted(img1_resize,0.5,img2_resize,0.5,0)
blend3 = cv.addWeighted(img1_resize,0.8,img2_resize,0.2,0)

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(blend1)
plt.title("0.2 : 0.8")

plt.subplot(1,3,2)
plt.imshow(blend2)
plt.title("0.5 : 0.5")

plt.subplot(1,3,3)
plt.imshow(blend3)
plt.title("0.8 : 0.2")

plt.show()


# ==========================================
# Bagian D : Image Negative
# ==========================================
img_negative = 255 - img1_resize

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(img1_resize)
plt.title("Citra Asli")

plt.subplot(1,2,2)
plt.imshow(img_negative)
plt.title("Citra Negative")

plt.show()

show_histogram(img1_resize, "Histogram Asli")
show_histogram(img_negative, "Histogram Negative")


# ==========================================
# Bagian E : Transformasi Logaritmik
# ==========================================
c = 255 / np.log10(1 + np.max(img1_resize))

img_log = c * np.log10(img1_resize + 1)
img_log = np.array(img_log, dtype=np.uint8)

print("\n===== LOG TRANSFORM =====")
print("Pixel minimum sebelum :", np.min(img1_resize))
print("Pixel maksimum sebelum :", np.max(img1_resize))

print("Pixel minimum sesudah :", np.min(img_log))
print("Pixel maksimum sesudah :", np.max(img_log))

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(img1_resize)
plt.title("Asli")

plt.subplot(1,2,2)
plt.imshow(img_log)
plt.title("Log Transform")

plt.show()

show_histogram(img1_resize, "Histogram Asli")
show_histogram(img_log, "Histogram Log")


# ==========================================
# Bagian F : Transformasi Gamma
# ==========================================
gamma_values = [0.5,1,2,2.5]

plt.figure(figsize=(15,8))

for i,gamma in enumerate(gamma_values):

    img_norm = img1_resize/255.0

    img_gamma = np.power(img_norm,gamma)
    img_gamma = np.uint8(img_gamma*255)

    plt.subplot(2,2,i+1)
    plt.imshow(img_gamma)
    plt.title("Gamma = "+str(gamma))

plt.show()

# Histogram gamma
for gamma in gamma_values:

    img_norm = img1_resize/255.0
    img_gamma = np.power(img_norm,gamma)
    img_gamma = np.uint8(img_gamma*255)

    show_histogram(img_gamma, "Histogram Gamma = "+str(gamma))


# ==========================================
# Tabel Perbandingan Gamma
# ==========================================
print("\nTABEL PERBANDINGAN GAMMA")
print("-------------------------------------------")
print("Gamma\tEfek")
print("0.5\tCitra lebih terang")
print("1\tTidak berubah")
print("2\tCitra lebih gelap")
print("2.5\tLebih gelap dan kontras meningkat")
print("-------------------------------------------")

print("\nProgram selesai.")