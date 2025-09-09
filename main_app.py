# Library imports
import numpy as np
import streamlit as st
import cv2
from keras.models import load_model
import tensorflow as tf

# Loading the Model
model = load_model('plant_disease_model.h5')
                   
# Name of Classes
CLASS_NAMES = ('Tomato-Bacterial_spot', 'Potato-Early_blight', 'Corn-Common_rust')

# Dictionary untuk penjelasan penyakit
DISEASE_INFO = {
    'Tomato-Bacterial_spot': {
        'name': 'Bercak Bakteri pada Tomat',
        'description': 'Penyakit yang disebabkan oleh bakteri yang menyerang daun, batang, dan buah tomat.',
        'symptoms': [
            'Munculnya bercak-bercak kecil berwarna coklat gelap pada daun',
            'Bercak memiliki tepi yang tidak beraturan',
            'Daun menguning dan rontok',
            'Buah tomat juga bisa terkena bercak hitam'
        ],
        'causes': 'Disebabkan oleh bakteri Xanthomonas campestris. Penyebaran dipercepat oleh cuaca lembab dan hangat.',
        'prevention': [
            'Gunakan benih yang bebas penyakit',
            'Jaga jarak tanam yang cukup untuk sirkulasi udara',
            'Hindari penyiraman pada daun, siram pada pangkal tanaman',
            'Buang dan musnahkan tanaman yang terinfeksi',
            'Rotasi tanaman dengan jenis yang berbeda'
        ],
        'treatment': 'Semprotkan fungisida berbahan tembaga atau streptomycin sesuai dosis anjuran.'
    },
    'Potato-Early_blight': {
        'name': 'Busuk Daun Awal pada Kentang',
        'description': 'Penyakit jamur yang menyerang daun kentang, dimulai dari daun bagian bawah.',
        'symptoms': [
            'Bercak coklat dengan lingkaran konsentris (seperti target)',
            'Dimulai dari daun tua bagian bawah',
            'Daun menguning dan mengering',
            'Umbi kentang bisa membusuk dengan bercak hitam'
        ],
        'causes': 'Disebabkan oleh jamur Alternaria solani. Berkembang pada kondisi hangat dan lembab.',
        'prevention': [
            'Pilih varietas kentang yang tahan penyakit',
            'Jaga kebersihan lahan dari sisa tanaman',
            'Atur jarak tanam yang baik',
            'Hindari pemupukan nitrogen berlebihan',
            'Penyiraman di pagi hari agar tanaman cepat kering'
        ],
        'treatment': 'Aplikasi fungisida berbahan aktif mankozeb, klorotalonil, atau azoxystrobin.'
    },
    'Corn-Common_rust': {
        'name': 'Karat Daun pada Jagung',
        'description': 'Penyakit jamur yang menyebabkan munculnya bintik-bintik karat pada daun jagung.',
        'symptoms': [
            'Bintik-bintik kecil berwarna coklat kemerahan pada daun',
            'Bintik berkembang menjadi pustula (benjolan) yang pecah',
            'Serbuk berwarna coklat karat keluar dari pustula',
            'Daun menguning dan mengering prematur'
        ],
        'causes': 'Disebabkan oleh jamur Puccinia sorghi. Menyebar melalui angin dan kondisi lembab.',
        'prevention': [
            'Tanam varietas jagung yang tahan karat',
            'Hindari penanaman terlalu rapat',
            'Bersihkan gulma di sekitar tanaman',
            'Rotasi tanaman dengan jenis bukan jagung',
            'Panen tepat waktu sebelum penyakit parah'
        ],
        'treatment': 'Semprot fungisida berbahan triazol atau strobilurin saat gejala awal muncul.'
    }
}

# Setting Title of App
st.title("🌱 AgroPulse - Deteksi Penyakit Tanaman")
st.markdown("Upload gambar daun tanaman untuk mendeteksi penyakitnya")

# Uploading the plant image
plant_image = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])
submit = st.button('🔍 Prediksi Penyakit')

# On predict button click
if submit:
    if plant_image is not None:
        # Convert the file to an opencv image.
        file_bytes = np.asarray(bytearray(plant_image.read()), dtype=np.uint8)
        opencv_image = cv2.imdecode(file_bytes, 1)
       
        # Displaying the image
        st.image(opencv_image, channels="BGR", caption="Gambar yang diupload")
        
        # Resizing the image
        opencv_image_resized = cv2.resize(opencv_image, (256, 256))
       
        # Convert image to 4 Dimension
        opencv_image_resized = opencv_image_resized.reshape(1, 256, 256, 3)
       
        # Make Prediction
        Y_pred = model.predict(opencv_image_resized)
        confidence = np.max(Y_pred) * 100
        result = CLASS_NAMES[np.argmax(Y_pred)]
        
        # Tampilkan hasil prediksi
        plant_name = result.split('-')[0]
        disease_name = result.split('-')[1]
        
        st.success(f"**Hasil Deteksi:** Ini adalah daun {plant_name} dengan penyakit {disease_name}")
        st.info(f"**Tingkat Keyakinan:** {confidence:.1f}%")
        
        # Tampilkan informasi detail penyakit
        if result in DISEASE_INFO:
            disease_info = DISEASE_INFO[result]
            
            st.markdown("---")
            st.header(f"📋 Informasi Detail: {disease_info['name']}")
            
            # Deskripsi penyakit
            st.subheader("🔍 Apa itu penyakit ini?")
            st.write(disease_info['description'])
            
            # Gejala
            st.subheader("🚨 Gejala yang Terlihat:")
            for symptom in disease_info['symptoms']:
                st.write(f"• {symptom}")
            
            # Penyebab
            st.subheader("🦠 Penyebab:")
            st.write(disease_info['causes'])
            
            # Pencegahan
            st.subheader("🛡️ Cara Pencegahan:")
            for prevention in disease_info['prevention']:
                st.write(f"• {prevention}")
            
            # Pengobatan
            st.subheader("💊 Cara Pengobatan:")
            st.write(disease_info['treatment'])
            
            # Peringatan
            st.warning("⚠️ **Penting:** Konsultasikan dengan ahli pertanian setempat untuk penanganan yang tepat sesuai kondisi lahan Anda.")
        
    else:
        st.error("Silakan upload gambar terlebih dahulu!")