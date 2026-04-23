import streamlit as st
import cv2
import face_recognition
import os
import pandas as pd
import numpy as np
from PIL import Image, ImageOps
from src.styles import TITLE_STYLE, SIDEBAR_STYLE
from src.streamlit_utils import DataContent
from datetime import datetime

st.set_page_config(
    page_title="VISITOR AUTHENTICATION",
    layout="wide",
    initial_sidebar_state="expanded",
)

REGISTERED_FOLDER = "registered_faces"
FACE_ENCODING_FILE = "known_faces.npy"
LOG_EXCEL_FILE = "visitor_log.xlsx"
LOG_CSV_FILE = "visitor_log.csv"


def ensure_rgb_uint8_contiguous(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("Image is empty.")

    image = np.asarray(image)

    if image.ndim == 2:
        image = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGBA2RGB)
        elif image.shape[2] == 3:
            image = image.astype(np.uint8)
        else:
            raise ValueError(f"Unsupported channel count: {image.shape[2]}")
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    if image.dtype != np.uint8:
        image = image.astype(np.uint8)

    image = np.ascontiguousarray(image)
    return image


def load_uploaded_image_as_rgb(uploaded_file) -> tuple[Image.Image, np.ndarray]:
    pil_image = Image.open(uploaded_file)
    pil_image = ImageOps.exif_transpose(pil_image)
    pil_image = pil_image.convert("RGB")

    image = np.array(pil_image, dtype=np.uint8)
    image = ensure_rgb_uint8_contiguous(image)
    return pil_image, image


if not os.path.exists(REGISTERED_FOLDER):
    os.makedirs(REGISTERED_FOLDER)

if os.path.exists(FACE_ENCODING_FILE):
    known_faces = np.load(FACE_ENCODING_FILE, allow_pickle=True).item()
else:
    known_faces = {}

if os.path.exists(LOG_EXCEL_FILE):
    visitor_log = pd.read_excel(LOG_EXCEL_FILE)
else:
    visitor_log = pd.DataFrame(columns=["Timestamp", "Name", "Status"])


def log_visitor(name, status):
    global visitor_log
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_entry = pd.DataFrame([[timestamp, name, status]], columns=["Timestamp", "Name", "Status"])
    visitor_log = pd.concat([visitor_log, new_entry], ignore_index=True)
    visitor_log.to_excel(LOG_EXCEL_FILE, index=False)
    visitor_log.to_csv(LOG_CSV_FILE, index=False)


def display_registered_persons():
    st.header("REGISTERED CANDIDATES")
    if not known_faces:
        st.write("No registered persons found.")
        return

    for name in known_faces.keys():
        image_path = os.path.join(REGISTERED_FOLDER, f"{name}.jpg")
        if os.path.exists(image_path):
            st.image(image_path, caption=name, width=150)
        else:
            st.write(f"Image not found for {name}")


def run_video_stream():
    on = st.toggle("TURN CCTV ON / OFF")

    frame_placeholder = st.empty()
    name_placeholder = st.empty()
    result_placeholder = st.empty()

    if not on:
        frame_placeholder.empty()
        name_placeholder.empty()
        result_placeholder.empty()
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("Could not open camera.")
        return

    known_face_values = list(known_faces.values())
    known_face_names = list(known_faces.keys())

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                st.error("Failed to capture video.")
                break

            try:
                frame = np.asarray(frame, dtype=np.uint8)

                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                elif frame.ndim == 3 and frame.shape[2] == 4:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

                small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                rgb_small_frame = ensure_rgb_uint8_contiguous(rgb_small_frame)

                face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")
                face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            except Exception as e:
                st.error(f"Camera frame processing error: {e}")
                break

            face_names = []

            for face_encoding in face_encodings:
                name = "Unknown"

                if known_face_values:
                    matches = face_recognition.compare_faces(
                        known_face_values,
                        face_encoding,
                        tolerance=0.6,
                    )
                    face_distances = face_recognition.face_distance(known_face_values, face_encoding)
                    best_match_index = int(np.argmin(face_distances))

                    if matches[best_match_index]:
                        name = known_face_names[best_match_index]

                face_names.append(name)
                log_visitor(name, "Recognized" if name != "Unknown" else "Unrecognized")

            for (top, right, bottom, left), name in zip(face_locations, face_names):
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4

                cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
                cv2.putText(
                    frame,
                    name,
                    (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1.0,
                    (255, 255, 255),
                    1,
                )

            display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(display_frame, channels="RGB", width="stretch")

            if face_names:
                result_placeholder.write(face_names)

                if "Unknown" in face_names:
                    name_placeholder.markdown(
                        "<div style='background-color:#FF5733;padding:10px'>"
                        "<h2 style='color:white;font-size:24px'>Access Denied</h2></div>",
                        unsafe_allow_html=True,
                    )
                else:
                    name_placeholder.markdown(
                        "<div style='background-color:#58D68D;padding:10px'>"
                        "<h2 style='color:white;font-size:24px'>Access Granted</h2></div>",
                        unsafe_allow_html=True,
                    )
            else:
                name_placeholder.markdown(
                    "<div style='background-color:#FF5733;padding:10px'>"
                    "<h2 style='color:white;font-size:24px'>Standing by for facial recognition...</h2></div>",
                    unsafe_allow_html=True,
                )
    finally:
        cap.release()


def main():
    st.markdown(TITLE_STYLE, unsafe_allow_html=True)
    st.markdown(SIDEBAR_STYLE, unsafe_allow_html=True)
    st.markdown(
        '<h1 class="styled-title">Visitor Authentication Based on Face Recognition Application</h1>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<div class="sidebar-title">Select Options</div>', unsafe_allow_html=True)

    if "page" not in st.session_state:
        st.session_state["page"] = "Problem Statement"

    if st.sidebar.button("Problem Statement"):
        st.session_state["page"] = "Problem Statement"
    if st.sidebar.button("Register a Person"):
        st.session_state["page"] = "Register a Person"
    if st.sidebar.button("Show Registered Faces"):
        st.session_state["page"] = "Show Registered Faces"
    if st.sidebar.button("Logs of Visitors"):
        st.session_state["page"] = "Logs of Visitors"
    if st.sidebar.button("Machine Learning Models Used"):
        st.session_state["page"] = "Machine Learning Models Used"
    if st.sidebar.button("Model Predictions"):
        st.session_state["page"] = "Model Predictions"

    if st.session_state["page"] == "Problem Statement":
        st.image("./images/istockphoto-1096749684-612x612.jpg", width=400)
        st.markdown(DataContent.problem_statement)

    elif st.session_state["page"] == "Register a Person":
        st.title("Register a Person")

        left_col, right_col = st.columns([2, 1])

        with right_col:
            st.subheader("Registration Panel")
            uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
            new_person_name = st.text_input("Enter Name")

            if uploaded_file:
                with left_col:
                    st.subheader("Uploaded Image Preview")
                    st.image(uploaded_file, caption="Uploaded Image", width=150)

            if st.button("Register Person"):
                if uploaded_file and new_person_name:
                    try:
                        pil_image, image = load_uploaded_image_as_rgb(uploaded_file)
                        face_locations = face_recognition.face_locations(image, model="hog")
                        encodings = face_recognition.face_encodings(image, face_locations)

                        if len(encodings) == 0:
                            st.error("No face detected in the image. Try another.")
                        elif len(encodings) > 1:
                            st.error("Multiple faces detected. Please upload an image with only one face.")
                        else:
                            image_path = os.path.join(REGISTERED_FOLDER, f"{new_person_name}.jpg")
                            pil_image.save(image_path, format="JPEG")

                            known_faces[new_person_name] = encodings[0]
                            np.save(FACE_ENCODING_FILE, known_faces)

                            st.success(f"{new_person_name} registered successfully!")
                    except Exception as e:
                        st.error(f"Error processing image: {e}")
                else:
                    st.warning("Please upload an image and enter a name.")

        st.subheader("Delete a Registered Person")
        if known_faces:
            delete_name = st.selectbox("Select a person to delete", list(known_faces.keys()))
            if st.button("Delete Person"):
                if delete_name in known_faces:
                    del known_faces[delete_name]
                    np.save(FACE_ENCODING_FILE, known_faces)

                    image_path = os.path.join(REGISTERED_FOLDER, f"{delete_name}.jpg")
                    if os.path.exists(image_path):
                        os.remove(image_path)

                    st.success(f"{delete_name} has been deleted!")

    elif st.session_state["page"] == "Show Registered Faces":
        display_registered_persons()

    elif st.session_state["page"] == "Logs of Visitors":
        st.header("Visitor Log History")
        st.dataframe(visitor_log, width="stretch", height=600)

    elif st.session_state["page"] == "Machine Learning Models Used":
        st.markdown(DataContent.ml_models)

    elif st.session_state["page"] == "Model Predictions":
        st.title("Model Predictions - Live Face Recognition")
        run_video_stream()


if __name__ == "__main__":
    main()